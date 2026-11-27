// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <string>
#include <set>
#include <tracy/Tracy.hpp>
#include "flat_routed_expert_program_factory.hpp"

#include "flat_routed_expert_plan.hpp"
#include "ttnn/operations/experimental/moe_block/common/chip_program.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>

#include <tt-metalium/circular_buffer.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <unordered_map>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace factory_detail {
using tt::tt_metal::CoreCoord;
// The flat expert's compile-time options by name (kernels/flat_options.hpp): every kernel of the program gets all of
// them as named compile-time args; a kernel's own values (its CBs, its semaphores) are added on top
using Options = std::map<std::string, uint32_t>;

constexpr uint32_t XRD_BATCH = 2, DW_BATCH = 2;
// semaphore ids (16 created in order on every role core)
constexpr uint32_t DATA = 4, HARR = 5, GO = 6, DONE = 7, GATH = 8, XARR = 9, SFREE = 10, HSFREE = 12, GATH1 = 14,
                   GATH2 = 15;
// the gate/up cores' grant counter: the receiver counts the landing slots it frees, the weight reads
// (gate_up_weight_read.hpp) fill granted slots only (id 1 is otherwise unused on them)
constexpr uint32_t GRANT = 1;
constexpr const char* KDIR = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/device/kernels/";

// A runtime-arg list whose buffer-address words are recorded for the cache-hit patch.
struct Args {
    std::vector<uint32_t> v;
    std::vector<std::tuple<uint32_t, FlatAddr, uint32_t>> addr;
    Args& lit(uint32_t x) {
        v.push_back(x);
        return *this;
    }
    Args& lits(const std::vector<uint32_t>& xs) {
        v.insert(v.end(), xs.begin(), xs.end());
        return *this;
    }
    Args& a(FlatAddr s, uint32_t off = 0) {
        addr.emplace_back(v.size(), s, off);
        v.push_back(off);
        return *this;
    }
    Args& cat(const Args& o) {
        for (const auto& [i, s, off] : o.addr) {
            addr.emplace_back(v.size() + i, s, off);
        }
        v.insert(v.end(), o.v.begin(), o.v.end());
        return *this;
    }
};

tt::DataFormat w_format(bool bf8) { return bf8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b; }

// `options` with some changed (a kernel's own values)
Options with(Options options, std::initializer_list<std::pair<const std::string, uint32_t>> changes) {
    for (const auto& [name, value] : changes) {
        TT_FATAL(options.contains(name), "flat_routed_expert: no option {}", name);
        options[name] = value;
    }
    return options;
}

// `options` with values added (a kernel's own named compile-time args: the names its header lists)
Options with_added(Options options, std::initializer_list<std::pair<const std::string, uint32_t>> values) {
    for (const auto& [name, value] : values) {
        TT_FATAL(!options.contains(name), "flat_routed_expert: option {} is already set", name);
        options[name] = value;
    }
    return options;
}

// A kernel into the program descriptor: its handle is its index in the descriptor's kernels (the Program built from
// the descriptor creates the kernels in that order).

// MEASUREMENT ONLY (never commit): MOE_ZZ_DEFINES="A=1;B" -> kernel defines (probes)
[[maybe_unused]] static void zz_env_defines(tt::tt_metal::KernelDescriptor& k) {
    const char* e = std::getenv("MOE_ZZ_DEFINES");
    if (e == nullptr) {
        return;
    }
    const std::string s(e);
    for (size_t i = 0; i < s.size();) {
        size_t j = s.find(';', i);
        if (j == std::string::npos) {
            j = s.size();
        }
        const std::string kv = s.substr(i, j - i);
        i = j + 1;
        if (kv.empty()) {
            continue;
        }
        const size_t q = kv.find('=');
        k.defines.emplace_back(kv.substr(0, q), q == std::string::npos ? std::string("1") : kv.substr(q + 1));
    }
}

tt::tt_metal::KernelHandle add_kernel(
    tt::tt_metal::ProgramDescriptor& program, tt::tt_metal::KernelDescriptor kernel_descriptor) {
    program.kernels.push_back(std::move(kernel_descriptor));
    return static_cast<tt::tt_metal::KernelHandle>(program.kernels.size() - 1);
}

// A core's runtime args: a second call for the same core replaces its args (the Program API's SetRuntimeArgs).
void set_runtime_args(
    tt::tt_metal::KernelDescriptor& kernel_descriptor, const CoreCoord& core, std::vector<uint32_t> runtime_args) {
    for (auto& [args_core, core_args] : kernel_descriptor.runtime_args) {
        if (args_core == core) {
            core_args = std::move(runtime_args);
            return;
        }
    }
    kernel_descriptor.runtime_args.emplace_back(core, std::move(runtime_args));
}
}  // namespace factory_detail
using namespace factory_detail;

std::vector<std::pair<std::string, uint32_t>> flat_schedule_options(
    const FlatRoutedExpertConfig& cfg, const FlatRoutedExpertPlan& p) {
    // pinning (expert_schedule.hpp): only a dominant expert, at least this many times the others' mean sub-blocks
    constexpr uint32_t kPinMinRatio = 8;
    return {
        {"max_experts", flat_max_experts(p)},
        {"rows_per_sub_block", p.row_tiles_per_sub_block * 32},
        {"gate_up_ring_regions", p.gate_up_weight_ring_blocks / p.gate_up_k_blocks},
        {"pin_chunk_sub_blocks", cfg.pin},
        {"pin_min_ratio", cfg.pin ? kPinMinRatio : 0u}};
}

FlatProgramHandles add_flat_routed_expert_program(
    tt::tt_metal::ProgramDescriptor& program,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& cfg,
    const FlatRoutedExpertPlan& p,
    const FlatRoutedExpertInputs& t) {
    using namespace tt::tt_metal;
    auto* device = &mesh_device;
    FlatProgramHandles sv;
    const auto phys = [device](const CoreCoord& c) { return device->worker_core_from_logical_core(c); };
    const auto pk = [&](const CoreCoord& c) {
        const auto q = phys(c);
        return static_cast<uint32_t>((q.x << 16) | q.y);
    };
    const uint32_t E = p.experts_per_chip, MT = p.row_tiles_per_sub_block, NP = p.gate_up_pairs_per_core,
                   V = p.sub_blocks_per_chip, It = p.intermediate_tiles, Ht = p.hidden_tiles;
    const uint32_t w_tile = p.weight_tile_bytes, banks = p.dram_banks, NR = p.gate_up_rectangles.size();
    const uint32_t n_slots = p.gate_up_weight_slots, ngu = p.gate_up_cores.size(), ND = p.down_cores.size();
    TT_FATAL(
        n_slots == banks,
        "flat_routed_expert: one gate/up weight slot a DRAM bank ({} slots, {} banks)",
        n_slots,
        banks);
    // x after the tilize and h after gate/up: bfp8 tiles, or bf16 with layout.x_bf16 / h_bf16 (the plan's sizes)
    const uint32_t x_tile = p.x_tile_bytes, h_tile = p.h_tile_bytes;
    // the x path's blocks: a row pass's rows with row passes (each pass then reads and frees its own x blocks, so the
    // next sub-block's x streams in through the whole sub-block, not only behind its last pass), else a sub-block's.
    // The ring keeps its bytes: x_ring_blocks of MT rows hold MT / XR times as many x blocks.
    uint32_t XR = p.gate_up_row_passes && !p.gate_up_full_sync &&
                          !(std::getenv("FLAT_X_FULL_ROWS") && std::getenv("FLAT_X_FULL_ROWS")[0] == '1')
                      ? std::max(1u, 4 / p.gate_up_weight_tiles_per_row)
                      : MT;
    // K split: one-row passes, but the relays' per-block costs want large x blocks - a whole sub-block's (GLM-5.3 4x4 M
    // 320 at x blocks of 1 / 2 / 4 row tiles: 1203 / 1100 / 1088 us)
    if (p.gate_up_k_split > 1) {
        XR = MT;
    }
    // (MEASUREMENT: FLAT_XR=n - the x blocks' row tiles, a multiple of the passes' that divides MT)
    if (const char* e = std::getenv("FLAT_XR"); e != nullptr && std::atoi(e) > 0) {
        XR = std::atoi(e);
    }
    TT_FATAL(MT % XR == 0, "flat_routed_expert: x rows {} do not divide the sub-block's {}", XR, MT);
    const uint32_t x_blk = MT * kKBlk, x_ring_bytes = p.x_ring_blocks * x_blk * x_tile;
    const uint32_t x_bytes = XR * kKBlk * x_tile;  // an x block
    const uint32_t PIN = cfg.pin;
    TT_FATAL(NR == 2, "flat_routed_expert: two gate/up rectangles");
    // K split (WIP): gate/up core ci is K part part_of(ci) of its column group (core j of a weight slot: part j % KS),
    // its partner core ci ^ 1 (KS 2: the slot's cores come in partner pairs)
    const uint32_t KS = p.gate_up_k_split;
    auto part_of = [&](uint32_t ci) { return (ci % p.gate_up_cores_per_weight_slot) % KS; };
    TT_FATAL(KS == 1 || (KS == 2 && p.units_per_core == 0), "flat_routed_expert: k split {} (2, whole pairs)", KS);

    // ---- per-core pieces ----
    std::vector<uint32_t> head_xy, gu_xy;
    const uint32_t coord_xy = pk(p.coordinator_cores[0]);
    for (uint32_t d : p.down_chain_heads) {
        head_xy.push_back(pk(p.down_cores[d]));
    }
    for (uint32_t i = 0; i < ngu; ++i) {
        gu_xy.push_back(pk(p.gate_up_cores[i]));
    }
    std::vector<std::vector<uint32_t>> rect_cores(NR);
    for (uint32_t ci = 0; ci < ngu; ++ci) {
        rect_cores[p.rectangle_of(p.gate_up_cores[ci])].push_back(ci);
    }
    // x delivery: x read once by the helpers (the plan's two full rectangles, one helper each) and unicast snakes, no
    // multicast: the NOC0 wedge of a relay's multicast into the gate/up rectangle beside the weight and DRAM
    // traffic. Each primary unicasts its blocks into its rectangle's snake head; the gate/up cores forward them
    // along the snake (down a column, wrapping inside the rectangle, one column over, on down), each piece once its
    // successor has freed the block's slot. One snake a rectangle (2: the relay writes every block twice - GLM-5.3 M
    // 1024 238.7 vs 205.5 us / expert, multicast 211.5), 4 cut-through pieces, the forwarder on the gate/up NCRISC
    // (gate_up_x_forwarder.cpp) on NOC0 with 3 or 6 pieces in flight (below), the receiver (gate_up_core_reader.cpp,
    // BRISC) on NOC1.
    const auto aligned = [&](uint32_t n) { return x_bytes % n == 0 && (x_bytes / n) % 16 == 0; };
    uint32_t x_pieces = aligned(4) ? 4 : (aligned(2) ? 2 : 1);
    // (split x path: a row tile a piece, the pieces' size before the split - GLM-5.3 4x4 M 320 with the split, 4 / 2
    // pieces a block of 2 row tiles: 1192.4 / 1055.4 us; the forwarder's pieces in flight carry half the bytes at 4)
    if (XR < MT && aligned(XR)) {
        x_pieces = XR;
    }
    if (const char* e = std::getenv("FLAT_X_PIECES"); e != nullptr && aligned(std::atoi(e))) {  // (MEASUREMENT ONLY)
        x_pieces = std::atoi(e);
    }
    // The forwarder keeps X_FWD_DEPTH pieces in flight while it forwards an expert of at least X_FWD_DEEP_ROW_TILES row
    // tiles, X_FWD_SHALLOW below. Against 3 everywhere (P150): GLM-5.3 4x4 10240 uniform -5.1% / zipf -2.7%, 8x4 10240
    // -3.1%, DSV4.1-Flash 8x4 5120 hot -12.1% / 10240 -6.3%, K3 8x4 5120 hot -2.8%; no case +0.3% or more. 6 everywhere
    // slowed the short experts (GLM-5.3-Flash +2.2%, M3 +1.9%; and GLM-5.3 8x4 5120 - 5 row tiles an expert - in the
    // MoE block on a Galaxy, b26a0166954); a threshold of 5 row tiles, too (M3 +1.8%); 8 missed DSV4.1-Flash 10240.
    // 8 pieces in flight: worse everywhere (the weight reads' transaction ids start at 8).
    // (MEASUREMENT ONLY overrides: FLAT_X_FWD_DEPTH / FLAT_X_FWD_SHALLOW)
    const uint32_t X_FWD_DEPTH =
        std::getenv("FLAT_X_FWD_DEPTH") ? uint32_t(std::atoi(std::getenv("FLAT_X_FWD_DEPTH"))) : 6u;
    const uint32_t X_FWD_SHALLOW =
        std::getenv("FLAT_X_FWD_SHALLOW") ? uint32_t(std::atoi(std::getenv("FLAT_X_FWD_SHALLOW"))) : 3u;
    constexpr uint32_t X_FWD_DEEP_ROW_TILES = 6;
    log_info(
        tt::LogOp,
        "flat_routed_expert: x read once (helpers), unicast snakes (snakes 1 pieces {} {} forwarder depth {})",
        x_pieces,
        std::getenv("FLAT_X_NOC1") != nullptr && std::getenv("FLAT_X_NOC1")[0] != '0' ? "BRISC NOC1 (mirrored)"
                                                                                       : "NCRISC NOC0",
        X_FWD_DEPTH);
    struct XLink {
        uint32_t pred = 0, succ0 = 0;
    };
    std::vector<XLink> xlink(ngu);
    // (MEASUREMENT ONLY, FLAT_X_MCAST=1: the primaries multicast x over their rectangles, no snake)
    const uint32_t x_mcast_bits = std::getenv("FLAT_X_MCAST") ? uint32_t(std::atoi(std::getenv("FLAT_X_MCAST"))) : 0u;
    const bool x_mcast = (x_mcast_bits & 1) != 0;
    // (MEASUREMENT ONLY, FLAT_X_HMCAST=1 with FLAT_X_MCAST=1: the helpers multicast x into both rectangles themselves)
    const bool x_hmcast = x_mcast && std::getenv("FLAT_X_HMCAST") != nullptr && std::getenv("FLAT_X_HMCAST")[0] != '0';
    TT_FATAL(!x_hmcast || (NR == 2 && ngu <= 64), "FLAT_X_HMCAST: two rectangles, 64 gate/up cores at most");
    std::vector<uint32_t> rect_index(ngu, 0);
    std::vector<uint32_t> x_head(NR * KS, 0);  // each rectangle's snake heads (a K part each; gate/up index)
    // MEASUREMENT ONLY (never commit), FLAT_X_NOC1=1: the snakes forward on NOC1 (north / west first): mirrored - from the
    // relay's row up a column (wrapping inside the rectangle), one column west, from the rectangle's east edge
    const bool x_noc1 = [] {
        const char* e = std::getenv("FLAT_X_NOC1");
        return e != nullptr && (e[0] == '1' || e[0] == '2');
    }();
    const bool x_mirror = x_noc1 || (std::getenv("FLAT_GU_SWAP") != nullptr && std::getenv("FLAT_GU_SWAP")[0] == '1');
    for (uint32_t k = 0; k < NR; ++k) {
        const auto [x0, x1, y0, y1] = p.gate_up_rectangles[k];
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> at;
        for (uint32_t ci : rect_cores[k]) {
            at[{p.gate_up_cores[ci].x, p.gate_up_cores[ci].y}] = ci;
        }
        const uint32_t W = x1 - x0 + 1, H = y1 - y0 + 1;
        TT_FATAL(at.size() == W * H, "flat x snakes: rectangle {} is not full of gate/up cores", k);
        // the snake: from the relay's row, down a column (wrapping inside the rectangle, one NoC hop a step, NOC0:
        // east / south), one column over, on down from that row - every core forwards once
        const uint32_t yr = std::clamp<uint32_t>(p.relay_cores[k].y, y0, y1);
        std::vector<uint32_t> seq;
        uint32_t row = yr;
        for (uint32_t i = 0; i < W; ++i) {
            for (uint32_t r = 0; r < H; ++r) {
                const uint32_t y = x_mirror ? y0 + (row - y0 + H - r) % H : y0 + (row - y0 + r) % H;
                seq.push_back(at.at({x_mirror ? x1 - i : x0 + i, y}));
                if (r + 1 == H) {
                    row = y;  // the next column starts on this row
                }
            }
        }
        for (size_t j = 0; j < rect_cores[k].size(); ++j) {
            rect_index[rect_cores[k][j]] = j;
        }
        TT_FATAL(!x_mcast || rect_cores[k].size() + 4 <= kRelayWordsBytes / 4, "FLAT_X_MCAST: rectangle too large");
        TT_FATAL(KS == 1 || (!x_mcast && !x_noc1), "flat_routed_expert: the K split takes the unicast snakes on NOC0");
        if (x_mcast) {
            x_head[k] = seq.front();
            continue;
        }
        // (the K split: a snake a K part, its cores in the rectangle's snake order)
        for (uint32_t kp = 0; kp < KS; ++kp) {
            std::vector<uint32_t> sq;
            for (uint32_t ci : seq) {
                if (part_of(ci) == kp) {
                    sq.push_back(ci);
                }
            }
            x_head[k * KS + kp] = sq.front();
            for (size_t j = 0; j < sq.size(); ++j) {
                XLink& l = xlink[sq[j]];
                l.pred = j ? pk(p.gate_up_cores[sq[j - 1]]) : 0;
                l.succ0 = j + 1 < sq.size() ? pk(p.gate_up_cores[sq[j + 1]]) : 0;
            }
        }
    }
    // (MEASUREMENT ONLY, FLAT_DUMP_PLAN=1: the role cores, one line each - logical x y, NOC0 x y, role, details)
    if (std::getenv("FLAT_DUMP_PLAN") != nullptr) {
        const auto line = [&](const CoreCoord& c, const std::string& what) {
            const auto q = phys(c);
            log_info(tt::LogOp, "PLAN {} {} {} {} {}", c.x, c.y, q.x, q.y, what);
        };
        log_info(
            tt::LogOp,
            "PLANSIZE x_ring_blocks {} (of MT {} rows; x blocks of XR {} rows: {} B) gate/up weight ring {} blocks of "
            "{} B, k "
            "blocks {}, x_slots(x path) {}",
            p.x_ring_blocks,
            MT,
            XR,
            x_bytes,
            p.gate_up_weight_ring_blocks,
            p.weight_block_tiles * w_tile,
            p.gate_up_k_blocks,
            p.x_ring_blocks * MT / XR);
        for (uint32_t b = 0; b < p.bank_anchor_cores.size(); ++b) {
            line(p.bank_anchor_cores[b], fmt::format("anchor bank {}", b));
        }
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t j = 0; j < p.gate_up_cores_per_weight_slot; ++j) {
                const uint32_t ci = p.gate_up_core_index(r, j);
                const auto& c = p.gate_up_cores[ci];
                line(
                    c,
                    fmt::format(
                        "gu {} bank {} j {} rect {} snake {} pred {:x} succ {:x}",
                        ci,
                        r,
                        j,
                        p.rectangle_of(c),
                        rect_index[ci],
                        xlink[ci].pred,
                        xlink[ci].succ0));
            }
        }
        for (uint32_t d = 0; d < ND; ++d) {
            const auto pr = p.down_chain_predecessor.find(d), su = p.down_chain_successor.find(d);
            line(
                p.down_cores[d],
                fmt::format(
                    "down {} pred {} succ {} banks {:x} cols {}",
                    d,
                    pr == p.down_chain_predecessor.end() ? -1 : int(pr->second),
                    su == p.down_chain_successor.end() ? -1 : int(su->second),
                    p.down_bank_pattern.empty() ? 0u : p.down_bank_pattern[d],
                    p.down_columns_per_core[d]));
        }
        for (uint32_t i = 0; i < p.relay_cores.size(); ++i) {
            line(p.relay_cores[i], fmt::format("relay {}", i));
        }
        for (uint32_t i = 0; i < p.idle_gate_up_cores.size(); ++i) {
            line(p.idle_gate_up_cores[i], "idle");
        }
    }
    const uint32_t ng_bytes = 4 * p.global_experts;
    Args dyn;
    dyn.a(FlatAddr::Counts).a(FlatAddr::Regions).lit(ng_bytes).lit(1).lit(1000000000).a(FlatAddr::Ids).lit(4 * E);

    // ---- compile-time options (kernels/flat_options.hpp) ----
    const uint32_t max_experts = flat_max_experts(p);
    const uint32_t meta_bytes = max_experts == 16 ? 512 : (max_experts == 32 ? 1024 : 2048);
    const uint32_t dyn_need = (ng_bytes + 63) / 64 * 64 + (4 * E + 63) / 64 * 64;
    uint32_t dyn_half = 512;
    while (dyn_half < dyn_need) {
        dyn_half *= 2;
    }
    const uint32_t nreg_gu = p.gate_up_weight_ring_blocks / p.gate_up_k_blocks;
    bool dn_reg = PIN != 0;
    for (uint32_t d = 0; d < ND && dn_reg; ++d) {
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(p.down_columns_per_core[d], It);
        const uint32_t k_blocks = It / kd;  // (kd divides It)
        dn_reg = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * k_blocks)) == nreg_gu * k_blocks;
    }
    // gate/up row passes: DST holds fewer row tiles of gate/up tiles than a sub-block has (4 fp32 tiles, half sync)
    const bool gu_rp = p.gate_up_row_passes && !p.gate_up_full_sync;
    // The program's options; a kernel's own (marked) are set per kernel below. Every kernel builds the schedule from
    // the same schedule options, so every core builds the same schedule.
    Options options;
    for (const auto& [name, value] : flat_schedule_options(cfg, p)) {
        options[name] = value;
    }
    options["down_weights_per_load"] = dn_reg ? 1 : 0;
    options["schedule_scratch_bytes"] = dyn_half;
    options["schedule_page_bytes"] = meta_bytes;
    options["local_experts"] = E;
    options["hidden_tiles"] = Ht;
    options["intermediate_tiles"] = It;
    options["x_tile_bytes"] = x_tile;
    options["h_tile_bytes"] = h_tile;
    options["super_block_tiles"] = p.super_block_tiles;
    options["super_blocks_per_sub_block"] = p.super_blocks;
    options["x_block_k_tiles"] = kKBlk;
    options["x_arrived_sem"] = XARR;
    options["x_slot_free_sem"] = SFREE;
    options["x_indexed"] = t.token_index.has_value() ? 1 : 0;
    options["x_chain_pieces"] = x_pieces;
    options["x_credit_sem"] = 0;  // (an x primary relay's own)
    // the gate/up cores: the x receiver's consumed / end counts for the x forwarder (semaphores 2 / 3, free there)
    options["x_consumed_sem"] = 2;
    options["x_end_sem"] = 3;
    // gate/up weights read by the gate/up cores (gate_up_weight_read.hpp): the receiver's grant counter (GRANT) and
    // its landed-blocks count (DATA), semaphore 0 the loads-list mailbox to the NCRISC reader
    options["gate_up_block_tiles"] = p.weight_block_tiles;
    options["gate_up_weight_ring_blocks"] = p.gate_up_weight_ring_blocks;
    options["gate_up_block_bytes"] = p.weight_block_tiles * w_tile;
    options["gate_up_blocks_per_expert"] = p.gate_up_k_blocks;
    // gate/up weight reads in flight a core: 1 at 16+ experts a chip of whole-tile gate / up (GLM-5.3 4x4: the 8 cores
    // of a bank then share it evenly - at 2 some waited 300-450 us at M 80, their slot-mates 6-30; M 80 / 160 / 240
    // -3 .. -4%), else 2 (1 slows 8 experts a chip and the 16-column units, up to +7%). (MEASUREMENT: FLAT_GU_RIF=n)
    const uint32_t gu_rif = E >= 16 && !p.half_width_gate_up ? 1 : FlatRoutedExpertPlan::gate_up_reads_in_flight;
    options["gate_up_reads_in_flight"] =
        std::getenv("FLAT_GU_RIF") ? uint32_t(std::atoi(std::getenv("FLAT_GU_RIF"))) : gu_rif;
    options["gate_up_read_pieces"] = p.gate_up_block_pieces;
    options["gate_up_mailbox_sem"] = 0;
    options["gate_up_grant_sem"] = GRANT;
    options["gate_up_data_sem"] = DATA;
    // the h exchange: the gate/up cores' slices into the down chain heads' buffers (one gather semaphore a buffer), go
    options["gate_up_core_count"] = ngu;
    options["gate_up_tile_pairs"] = NP;
    options["gate_up_k_split"] = KS;
    options["partial_slots"] = p.partial_slots;
    options["h_buffers"] = p.down_h_buffers;
    options["h_gather_sem_0"] = GATH;
    options["h_gather_sem_1"] = GATH1;
    options["h_gather_sem_2"] = GATH2;
    options["go_sem"] = GO;
    options["half_width_gate_up"] = p.half_width_gate_up ? 1 : 0;
    options["gate_up_units"] = p.units_per_core;
    options["gate_up_units_h_tiles"] = p.units_per_core ? p.h_tiles_per_core : 0;
    options["row_pass_rows"] = gu_rp ? std::max(1u, 4 / p.gate_up_weight_tiles_per_row) : 0;
    options["x_ring_blocks"] = p.x_ring_blocks * (MT / XR);
    options["x_row_tiles"] = XR;
    options["y_row_major"] = cfg.y_row_major ? 1 : 0;
    // (MEASUREMENT ONLY: the kernels' wait probes, kernels/zz_probes.hpp)
    // (MEASUREMENT ONLY: FLAT_GU_K_STEPS=0 - the gate/up matmul a matmul_block a K step, the A/B of matmul_block_k)
    options["gate_up_k_steps"] = std::getenv("FLAT_GU_K_STEPS") == nullptr || std::getenv("FLAT_GU_K_STEPS")[0] != '0';
    // gate/up matmul as custom_mm with a full [32, 32] in0 tile: bit-identical to matmul_block_k, 16.65 vs 18.14
    // cycles a tile matmul for the 2 x 2 x 8 block alone (GLM-5.3 4x4 M 320 / 480 -2.5% / -7.2%). (FLAT_GU_CMM=0: off)
    options["gate_up_custom_mm"] = std::getenv("FLAT_GU_CMM") == nullptr || std::getenv("FLAT_GU_CMM")[0] != '0';
    // the down matmul on custom_mm too (one call a weight block, h k-tile-major: in0 k step = the row tiles), LoFi only
    // (FLAT_DN_CMM=0: off)
    options["down_custom_mm"] = cfg.math_fidelity == static_cast<uint32_t>(MathFidelity::LoFi) &&
                                (std::getenv("FLAT_DN_CMM") == nullptr || std::getenv("FLAT_DN_CMM")[0] != '0');
    options["gate_up_skip_activation"] =
        std::getenv("FLAT_GU_SKIP_ACT") != nullptr && std::getenv("FLAT_GU_SKIP_ACT")[0] == '1';  // (MEASUREMENT ONLY)
    // (MEASUREMENT ONLY, FLAT_GU_SWAP=1: the gate/up RISCs swap NoCs - the BRISC on NOC0 reads the gate/up weights and
    // sends h, the NCRISC on NOC1 forwards x along the mirrored snake)
    const bool gu_swap = std::getenv("FLAT_GU_SWAP") != nullptr && std::getenv("FLAT_GU_SWAP")[0] == '1';
    options["gate_up_w_brisc"] =
        gu_swap || (std::getenv("FLAT_GU_W_NOC1") != nullptr && std::getenv("FLAT_GU_W_NOC1")[0] == '1');
    options["x_mcast"] = x_mcast_bits;
    options["zz_x_hmcast"] = x_hmcast ? uint32_t(std::atoi(std::getenv("FLAT_X_HMCAST"))) : 0u;
    options["gate_up_w_cap"] = std::getenv("FLAT_W_CAP") ? uint32_t(std::atoi(std::getenv("FLAT_W_CAP"))) : 0u;
    // Until a gate/up core has its first sub-block's x, it grants its weight reads 8 landing slots, not the ring's two
    // loads: the 64 cores' ring fill (2 experts' gate/up weights at once) slows the x snake's start, and the snake's
    // tail sets every core's pace (the h buffers). Loads of 24+ blocks only - shorter ones need the prefetch (GLM-5.3-
    // Flash, 16: +1.8% at 8, +3.7% at 4). Against no cap (P150): GLM-5.3 4x4 10240 -1.3% / zipf -0.6%, 8x4 5120 -1.0
    // .. -1.6%, 8x4 10240 -1.6% / -1.4%, K2.7 -1.1%. (FLAT_W_START=n: MEASUREMENT override, 0 off)
    options["gate_up_w_start"] = std::getenv("FLAT_W_START") ? uint32_t(std::atoi(std::getenv("FLAT_W_START")))
                                 : p.gate_up_k_blocks >= 24  ? 8u
                                                             : 0u;
    // x (the primaries' writes into the snake heads, the snake's forwarding) on unicast VC 3, its own: h is on 0, the
    // weight read requests and the default writes on 1, row-major y on 2 (the combine sets none). Against VC 1 (P150):
    // GLM-5.3 4x4 10240 1155.6 -> 1108.1 us (-4.1%), 8x4 10240 -4.0%, 8x4 5120 hot -2.2%, DSV4.1-Flash 10240 -1.4%; the
    // short experts within +1% (GLM-5.3-Flash +1.0%, 4x4 7680 +0.9%). (FLAT_X_VC=n: MEASUREMENT override)
    options["x_vc"] = std::getenv("FLAT_X_VC") ? uint32_t(std::atoi(std::getenv("FLAT_X_VC"))) : 3u;
    options["x_stateful"] = std::getenv("FLAT_X_STATE") != nullptr && std::getenv("FLAT_X_STATE")[0] == '1';
    options["x_mcast_vc"] = std::getenv("FLAT_X_MCAST_VC") ? uint32_t(std::atoi(std::getenv("FLAT_X_MCAST_VC"))) : 0u;
    // (MEASUREMENT ONLY: preload emulation, zz_probes.hpp)
    options["zz_pre_x"] = std::getenv("FLAT_PRE_X") ? uint32_t(std::atoi(std::getenv("FLAT_PRE_X"))) : 0u;
    options["zz_pre_w"] = std::getenv("FLAT_PRE_W") ? uint32_t(std::atoi(std::getenv("FLAT_PRE_W"))) : 0u;
    // (MEASUREMENT: FLAT_DN_D0 / FLAT_DN_D1 - the down weight reader starts expert 0's / expert 1's reads that many us
    // after its start, leaving the start's DRAM to the gate/up weights and x)
    options["zz_dn_d0"] = std::getenv("FLAT_DN_D0") ? uint32_t(std::atoi(std::getenv("FLAT_DN_D0"))) : 0u;
    options["zz_dn_d1"] = std::getenv("FLAT_DN_D1") ? uint32_t(std::atoi(std::getenv("FLAT_DN_D1"))) : 0u;
    options["zz_gu_rif0"] = std::getenv("FLAT_GU_RIF0") ? uint32_t(std::atoi(std::getenv("FLAT_GU_RIF0"))) : 0u;
    options["zz_y_brisc"] = std::getenv("FLAT_Y_BRISC") && std::getenv("FLAT_Y_BRISC")[0] == '1' ? 1u : 0u;
    // the down matmul's row MOP where custom_mm is not taken (down_compute.cpp); FLAT_DN_ROWMOP=0: off (MEASUREMENT)
    options["zz_x_read_skip"] =
        std::getenv("FLAT_X_READ_SKIP") ? uint32_t(std::atoi(std::getenv("FLAT_X_READ_SKIP"))) : 0u;
    options["zz_dn_row_mop"] = std::getenv("FLAT_DN_ROWMOP") && std::getenv("FLAT_DN_ROWMOP")[0] == '0' ? 0u : 1u;
    options["zz_y_noc0"] = std::getenv("FLAT_Y_NOC0") && std::getenv("FLAT_Y_NOC0")[0] == '1' ? 1u : 0u;
    options["zz_y_stagger"] = std::getenv("FLAT_Y_STAGGER") && std::getenv("FLAT_Y_STAGGER")[0] == '1' ? 1u : 0u;
    options["zz_y_cmd_buf"] = std::getenv("FLAT_Y_CMDBUF") && std::getenv("FLAT_Y_CMDBUF")[0] == '1' ? 1u : 0u;
    options["zz_pseudo_pull"] = std::getenv("FLAT_PSEUDO_PULL") && std::getenv("FLAT_PSEUDO_PULL")[0] == '1' ? 1u : 0u;
    options["zz_pseudo_tiles"] = std::getenv("FLAT_PSEUDO_TILES") && std::getenv("FLAT_PSEUDO_TILES")[0] == '1' &&
                                         std::getenv("FLAT_PSEUDO_PORTS") &&
                                         std::atoi(std::getenv("FLAT_PSEUDO_PORTS")) > 0
                                     ? 1u
                                     : 0u;
    options["zz_pseudo_ports"] =
        cfg.y_l1 && std::getenv("FLAT_PSEUDO_PORTS") ? uint32_t(std::atoi(std::getenv("FLAT_PSEUDO_PORTS"))) : 0u;
    options["zz_iso"] =
        std::getenv("FLAT_ISO") ? uint32_t(std::atoi(std::getenv("FLAT_ISO"))) : 0u;  // (MEASUREMENT ONLY)
    {  // (MEASUREMENT: FLAT_W1_CORES, zz_probes.hpp)
        uint32_t m[6] = {0, 0, 0, 0, 0, 0};
        if (const char* e = std::getenv("FLAT_W1_CORES"); e != nullptr) {
            std::string s(e);
            for (size_t i = 0; i < s.size();) {
                size_t j = s.find(';', i);
                if (j == std::string::npos) {
                    j = s.size();
                }
                const std::string xy = s.substr(i, j - i);
                i = j + 1;
                const size_t c = xy.find(',');
                if (c == std::string::npos) {
                    continue;
                }
                const uint32_t b = std::stoul(xy.substr(c + 1)) * 16 + std::stoul(xy.substr(0, c));
                TT_FATAL(b < 192, "FLAT_W1_CORES: {}", xy);
                m[b / 32] |= 1u << (b % 32);
            }
        }
        for (uint32_t w = 0; w < 6; ++w) {
            options[fmt::format("zz_w1m{}", w)] = m[w];
        }
    }
    {  // (MEASUREMENT: FLAT_BANK_PACE / FLAT_BANK_LAG / FLAT_BANK_TOK_T / FLAT_BANK_WD, zz_probes.hpp)
        const auto ev = [](const char* n, uint32_t d) {
            const char* e = std::getenv(n);
            return e != nullptr && e[0] != 0 ? uint32_t(std::atoi(e)) : d;
        };
        options["zz_bank_pace"] = ev("FLAT_BANK_PACE", 0);
        options["zz_bank_lag"] = ev("FLAT_BANK_LAG", 4);
        options["zz_bank_tok_t"] = ev("FLAT_BANK_TOK_T", 1);
        options["zz_bank_wd"] = ev("FLAT_BANK_WD", 50);
        options["zz_bank_rep"] = ev("FLAT_BANK_REP", 1);
    }
    options["zz_h_noc0"] = std::getenv("FLAT_H_NOC0") && std::getenv("FLAT_H_NOC0")[0] == '1' ? 1u : 0u;
    options["zz_h_vc"] = std::getenv("FLAT_H_VC") ? uint32_t(std::atoi(std::getenv("FLAT_H_VC"))) : 0u;
    options["zz_no_math"] = std::getenv("FLAT_NO_MATH") ? uint32_t(std::atoi(std::getenv("FLAT_NO_MATH"))) : 0u;
    options["zz_flat_probes"] = std::getenv("FLAT_ZZ_PROBES") != nullptr && std::getenv("FLAT_ZZ_PROBES")[0] == '1';
    options["y_row_major_rows"] = 0;  // (the down kernels': their column width's)
    options["down_core_count"] = ND;
    options["h_arrived_sem"] = HARR;
    options["h_slot_free_sem"] = HSFREE;
    options["down_done_sem"] = DONE;
    options["down_weight_banks"] = banks;
    options["down_columns"] = 0;  // (the down kernels': their column width's)
    options["down_k_block_tiles"] = 0;
    options["down_block_tiles"] = 0;
    options["down_weight_ring_blocks"] = 0;
    options["combine_writer_index_arg"] = 0;  // (the y writers', running with the combine)
    options["combine_report_arg"] = 0;
    options["combine_handoff_arg"] = 0;
    // h pieces per sub-block down the chains
    constexpr uint32_t H_PIECES = 32;

    // ---- kernels + runtime args ----
    // combine overlap (cfg.cmb_rt): a writer's own args end with its writer index (option combine_writer_index_arg),
    // then its report block (combine_report_arg: kFlatReportArgs; combine_handoff_arg: the kFlatYL1Args L1 hand-off
    // args) - per-core args, filled by set_flat_combine_report: the destinations differ by chip, and one program for
    // the mesh needs alike common args
    auto add_writer_rt = [&](KernelHandle k, const CoreCoord& c, Args args, uint32_t widx_arg) {
        if (cfg.cmb_rt) {
            TT_FATAL(
                args.v.size() == widx_arg && widx_arg < cfg.cmb_rt,
                "flat_routed_expert: {} writer args, the writer index planned at {} (cmb_rt {})",
                args.v.size(),
                widx_arg,
                cfg.cmb_rt);
            args.v.push_back(0);
            args.v.resize(args.v.size() + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0), 0u);
            sv.y_writers.emplace_back(k, c);
            sv.y_widx_arg = widx_arg;
            sv.y_report_arg = widx_arg + 1;
        }
        return args;
    };
    // the combine overlap (with_combine_overlap: row-major y, the writers report in slot order, cumulative counts)
    TT_FATAL(!cfg.cmb_rt || cfg.y_row_major, "flat_routed_expert: a combine overlap takes row-major y");
    // (a writer's per-core arg indices: the report after the writer index, the L1 hand-off after the report)
    auto writer_options = [&](const Options& base, uint32_t widx_arg) {
        if (!cfg.cmb_rt) {
            return base;
        }
        return with(
            base,
            {{"combine_writer_index_arg", widx_arg},
             {"combine_report_arg", widx_arg + 1},
             // (flat_with_program: y rows straight into the combine's L1)
             {"combine_handoff_arg", cfg.y_l1 ? widx_arg + 1 + kFlatReportArgs : 0u}});
    };
    auto add_rt = [&](KernelHandle k, const CoreCoord& c, const Args& args) {
        set_runtime_args(program.kernels[k], c, args.v);
        for (const auto& [i, s, off] : args.addr) {
            sv.patches.push_back({k, c, i, s, off});
        }
    };
    // Every data-movement kernel's positional compile-time args are the op's DRAM tensors' accessor args (a
    // TensorAccessorArgs chain is offset-based; every other compile-time arg is named), in flat_accessors.hpp's order:
    // x, y, counts, regions, expert ids, token index, the combine's y-row tables (the last two interleaved DRAM
    // placeholders when this program has none).
    std::vector<uint32_t> acc_ct;
    for (const Tensor* tensor : {&t.x, &t.output, &t.counts, &t.regions, &t.global_expert_ids}) {
        TensorAccessorArgs(*tensor->buffer()).append_to(acc_ct);
    }
    (t.token_index ? TensorAccessorArgs(*t.token_index->buffer()) : TensorAccessorArgs::create_dram_interleaved())
        .append_to(acc_ct);
    TensorAccessorArgs::create_dram_interleaved().append_to(acc_ct);
    auto dm = [&](const std::string& name,
                  const std::vector<CoreCoord>& cores,
                  DataMovementProcessor proc,
                  NOC noc,
                  const Options& kernel_options) {
        KernelDescriptor kernel_descriptor;
        kernel_descriptor.kernel_source = std::string(KDIR) + name;
        kernel_descriptor.source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel_descriptor.core_ranges = rect_ranges(cores);
        kernel_descriptor.compile_time_args = acc_ct;
        kernel_descriptor.named_compile_time_args = {kernel_options.begin(), kernel_options.end()};  // (sorted by name)
        // The kernels read the args table's names; standalone they stay runtime args (off, 0). The combine's
        // runtime_args_to_dram overwrites these when it converts the kernel.
        fill_args_table_named_args(kernel_descriptor);
        kernel_descriptor.opt_level = KernelBuildOptLevel::O2;  // (DataMovementConfig's default)
        zz_env_defines(kernel_descriptor);  // (MEASUREMENT ONLY: probes)
        kernel_descriptor.config =
            DataMovementConfigDescriptor{.processor = proc, .noc = noc, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
        return add_kernel(program, std::move(kernel_descriptor));
    };
    const auto fidelity = static_cast<MathFidelity>(cfg.math_fidelity);
    auto cp = [&](const std::string& name,
                  const std::vector<CoreCoord>& cores,
                  const Options& kernel_options,
                  bool fp32 = false,
                  bool full_sync = false) {
        KernelDescriptor kernel_descriptor;
        kernel_descriptor.kernel_source = std::string(KDIR) + name;
        kernel_descriptor.source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel_descriptor.core_ranges = rect_ranges(cores);
        kernel_descriptor.named_compile_time_args = {kernel_options.begin(), kernel_options.end()};  // (sorted by name)
        kernel_descriptor.opt_level = KernelBuildOptLevel::O3;  // (ComputeConfig's default)
        zz_env_defines(kernel_descriptor);                      // (MEASUREMENT ONLY: probes)
        kernel_descriptor.config =
            ComputeConfigDescriptor{.math_fidelity = fidelity, .fp32_dest_acc_en = fp32, .dst_full_sync_en = full_sync};
        return add_kernel(program, std::move(kernel_descriptor));
    };

    // row-major y (cfg.y_row_major): the down compute pack-untilizes, the writers send row segments (y_row_major.hpp)
    const bool yrm = cfg.y_row_major;
    // the row-major out CB (bf16 row tiles of PCD pages) takes what the down cores' arena holds after the out region's
    // start up to the CBs every arena core shares (meta 6 / counts 7 at meta_off, past the largest role; the plan's
    // 2 KB margin is kept), at most 2 MT (a virtual expert ahead) and 8 (the writers' transaction ids 8..15)
    auto yrm_rows = [&](uint32_t pw) {
        const uint32_t room = p.schedule_page_offset - p.down_output_offset - 2048;
        return std::min({room / (pw * 2048), 2 * MT, 8u});
    };
    // x relays: primaries (feed their snake) + helpers (read / tilize half of x each, into both primaries' rings)
    auto rl_off = [&](uint32_t idx) { return idx < NR ? 0 : (idx - NR) / NR + 1; };
    auto rl_sb = [&](uint32_t idx) {
        uint32_t n = 0;
        for (uint32_t g = 0; g < V * p.super_blocks; ++g) {
            n += g % p.relay_stride == rl_off(idx);
        }
        return n;
    };
    {
        // indexed mode: the token index address is the relay reader's last runtime arg (after dyn)
        const bool indexed = t.token_index.has_value();
        const uint32_t idx_arg = 3 + static_cast<uint32_t>(dyn.v.size());
        // the relay reads x in segments of sbt x 32 bf16 (one super-block row): a segment must not straddle two x
        // pages (they sit in different banks), so the page is a multiple of the segment or divides it
        const uint32_t x_page_bytes = t.x.logical_shape()[-1] * 2, seg_bytes = p.super_block_tiles * 64;
        TT_FATAL(
            x_page_bytes % seg_bytes == 0 || seg_bytes % x_page_bytes == 0,
            "flat_routed_expert: x page of {} B (hidden {} / x_pages_per_row {}) must be a multiple or a divisor of "
            "the {} B read segment",
            x_page_bytes,
            p.hidden,
            p.hidden / t.x.logical_shape()[-1],
            seg_bytes);
        TT_FATAL(kRmChunks % XRD_BATCH == 0, "flat_routed_expert: XRD_BATCH must divide the row-major chunks");
        // x reads on NOC1, the relays' sends on NOC0 (one RISC per NoC on a relay: dedicated-NoC mode)
        const std::vector<CoreCoord> x_helper_cores(p.relay_cores.begin() + NR, p.relay_cores.end());
        // the CB the reader fills with row-major chunks and the tilizer empties (x_row_major_cb), the CB of the tilized
        // super-blocks (x_super_block_cb)
        constexpr uint32_t X_ROW_MAJOR_CB = 0, X_SUPER_BLOCK_CB = 1;
        const Options x_reader_options = with_added(
            options,
            {{"x_row_major_cb", X_ROW_MAJOR_CB},
             {"x_page_bytes", t.x.logical_shape()[-1] * 2},
             {"row_chunks_per_read_barrier", XRD_BATCH},
             {"token_index_arg", idx_arg},
             {"x_pages_per_row", p.hidden / t.x.logical_shape()[-1]}});
        // (the helpers read / tilize all of x; the primaries only multicast it)
        // (MEASUREMENT ONLY, FLAT_XH_SWAP=1: the helper relays' x DRAM reads (BRISC) on NOC0 and their landing writes
        // (NCRISC) on NOC1 - each RISC still one NOC)
        const bool xh_swap = std::getenv("FLAT_XH_SWAP") != nullptr && std::getenv("FLAT_XH_SWAP")[0] == '1';
        const auto k_x_reader =
            dm("x_injector_reader.cpp",
               x_helper_cores,
               DataMovementProcessor::RISCV_0,
               xh_swap ? NOC::NOC_0 : NOC::NOC_1,
               x_reader_options);
        cp("x_injector_tilize_compute.cpp",
           x_helper_cores,
           with_added(options, {{"x_row_major_cb", X_ROW_MAJOR_CB}, {"x_super_block_cb", X_SUPER_BLOCK_CB}}));
        // one kernel per primary, its credits to the helpers on its own semaphore (5 / 6 there)
        std::vector<KernelHandle> k_x_injectors;
        k_x_injectors.reserve(NR);
        // (MEASUREMENT ONLY, FLAT_X_NOC1=2: the primaries east of their rectangles inject on their BRISC, NOC1 - one
        // hop west into the snake head)
        // (MEASUREMENT ONLY, FLAT_X_MCAST_NOC1=1: the primaries multicast from their (idle) BRISC on NOC1, in place)
        const bool inj_noc1 =
            (std::getenv("FLAT_X_NOC1") != nullptr && std::getenv("FLAT_X_NOC1")[0] == '2') ||
            (std::getenv("FLAT_X_MCAST_NOC1") != nullptr && std::getenv("FLAT_X_MCAST_NOC1")[0] == '1');
        for (uint32_t q = 0; q < NR; ++q) {
            k_x_injectors.push_back(
                dm("x_injector_writer.cpp",
                   {p.relay_cores[q]},
                   inj_noc1 ? DataMovementProcessor::RISCV_0 : DataMovementProcessor::RISCV_1,
                   inj_noc1 ? NOC::NOC_1 : NOC::NOC_0,
                   with(options, {{"x_credit_sem", 5 + q}})));
        }
        // one kernel per helper k: its arrivals are semaphore {4, 7}[k] on both primaries, its credits come back on 5
        // (primary 0) and 6 (primary 1)
        std::vector<KernelHandle> k_x_helpers;
        k_x_helpers.reserve(NR);
        for (uint32_t k = 0; k < NR; ++k) {
            k_x_helpers.push_back(
                dm("x_injector_helper_writer.cpp",
                   {p.relay_cores[NR + k]},
                   DataMovementProcessor::RISCV_1,
                   xh_swap ? NOC::NOC_1 : NOC::NOC_0,
                   with_added(
                       options,
                       {{"x_super_block_cb", X_SUPER_BLOCK_CB},
                        {"x_landing_slots", p.relay_landing_slots},
                        {"x_primary_data_sem", k ? 7u : 4u},
                        {"x_helper_credit_sem", 5}})));
        }
        // (a super-block as the x path ships it: XR row tiles - the primary places helper k's ring at k landing rings
        // of these, x_injector_writer.cpp)
        const uint32_t sbb = XR * p.super_block_tiles * x_tile;
        for (uint32_t idx = 0; idx < p.relay_cores.size(); ++idx) {
            const CoreCoord rl = p.relay_cores[idx];
            const uint32_t k = idx % NR;
            if (idx >= NR) {  // helper k: the super-blocks g % 2 == k of the whole stream
                Args xr;
                xr.a(FlatAddr::X).lit(NR).lit(k).cat(dyn);
                if (indexed) {
                    xr.a(FlatAddr::TokenIndex);
                }
                add_rt(k_x_reader, rl, xr);
            }
            if (idx < NR) {
                // the snake head and its freed word, helper 0's xy, the landing rings, their slots, helper 1's xy
                // (rectangle 0's first - helper k's ring k), then the expert_schedule.hpp args
                Args xm;
                const auto [rx0, rx1, ry0, ry1] = p.gate_up_rectangles[k];
                const auto c0 = phys(CoreCoord(rx0, ry0)), c1 = phys(CoreCoord(rx1, ry1));
                const uint32_t corners =
                    (uint32_t(c0.x) << 24) | (uint32_t(c0.y) << 16) | (uint32_t(c1.x) << 8) | uint32_t(c1.y);
                xm.a(FlatAddr::Arena, p.x_ring_offset)
                    .lit(x_mcast ? corners : pk(p.gate_up_cores[x_head[k * KS]]))
                    .a(FlatAddr::Words)
                    .lit(pk(p.relay_cores[NR]))
                    .a(FlatAddr::Arena, p.relay_landing_offset)
                    .lit(p.relay_landing_slots)
                    .lit(pk(p.relay_cores[NR + 1]));
                xm.cat(dyn);
                if (KS > 1) {  // (the K split: K part 1's snake head, after the schedule args)
                    xm.lit(pk(p.gate_up_cores[x_head[k * KS + 1]]));
                }
                add_rt(k_x_injectors[idx], rl, xm);
            } else {
                Args hl;
                hl.lit(pk(p.relay_cores[0]))  // (primary 0 first, ring k on both primaries)
                    .a(FlatAddr::Arena, p.relay_landing_offset + k * p.relay_landing_slots * sbb)
                    .lit(rl_sb(idx))
                    .lit(1)
                    .lit(0)
                    .cat(dyn);
                hl.lit(NR).lit(k);             // (x_injector_helper_writer.cpp: every NR-th super-block from k)
                hl.lit(pk(p.relay_cores[1]));  // (the second primary)
                if (x_hmcast) {  // (MEASUREMENT FLAT_X_HMCAST: this helper multicasts into both rectangles)
                    hl.a(FlatAddr::Arena, p.x_ring_offset);
                    for (uint32_t r = 0; r < NR; ++r) {
                        const auto [qx0, qx1, qy0, qy1] = p.gate_up_rectangles[r];
                        const auto d0 = phys(CoreCoord(qx0, qy0)), d1 = phys(CoreCoord(qx1, qy1));
                        hl.lit(
                            (uint32_t(d0.x) << 24) | (uint32_t(d0.y) << 16) | (uint32_t(d1.x) << 8) | uint32_t(d1.y));
                    }
                    hl.a(FlatAddr::Arena, p.relay_landing_offset).lit(ngu).lit(k == 0 ? XARR : 13u);
                }
                add_rt(k_x_helpers[k], rl, hl);
            }
        }
    }

    // gate/up cores
    {
        // the receiver (BRISC) on NOC1: on NOC0 the gate/up cores' h writes, the DRAM weight reads and x deliveries
        // into these same cores wedged the NoC (a relay stuck in noc_cmd_buf_ready or in its write barrier; ~1 in
        // 1e4..2e5 launches, any chip), a hardware hang the NoC probe test reproduces from the traffic alone
        // (tests/ttnn/unit_tests/operations/noc_hang_probe, op_skeleton). The receivers count their grants
        // locally; the x forwarder (NCRISC) on NOC0 reads their consumed count / end marker (options x_consumed_sem /
        // x_end_sem), one successor, X_FWD_SHALLOW / X_FWD_DEPTH pieces in flight
        const Options gu_reader_options = with_added(options, {{"x_cb", 0}, {"weight_cb", 1}, {"h_local_cb", 3}});
        TT_FATAL(
            x_bytes % x_pieces == 0 && (x_bytes / x_pieces) % 16 == 0,
            "flat_routed_expert: x pieces {} of a {} B x block must be 16 B aligned",
            x_pieces,
            x_bytes);
        // (MEASUREMENT ONLY, FLAT_X_NOC1: the receiver (BRISC, NOC1) forwards x along the mirrored snake; the NCRISC
        // keeps the weight reads and the upstream free reports on NOC0)
        const KernelHandle kr =
            dm("gate_up_core_reader.cpp",
               p.gate_up_cores,
               DataMovementProcessor::RISCV_0,
               gu_swap ? NOC::NOC_0 : NOC::NOC_1,
               with_added(gu_reader_options, {{"x_forward_depth", X_FWD_SHALLOW}, {"x_fwd_brisc", x_noc1 ? 1u : 0u}}));
        const KernelHandle k_x_forwarder =
            dm("gate_up_x_forwarder.cpp",
               p.gate_up_cores,
               DataMovementProcessor::RISCV_1,
               gu_swap ? NOC::NOC_1 : NOC::NOC_0,
               with_added(
                   options,
                   {{"x_forward_depth", X_FWD_DEPTH},
                    {"x_forward_depth_shallow", X_FWD_SHALLOW},
                    {"x_forward_deep_row_tiles", X_FWD_DEEP_ROW_TILES},
                    {"x_fwd_brisc", x_noc1 ? 1u : 0u}}));
        TT_FATAL(
            !p.half_width_gate_up || cfg.activation <= 3,
            "flat_routed_expert: half-width gate / up tiles take SiLU / SwiGLU-OAI / SiTU / clamped SiLU GLU only");
        const auto kc = cp("gate_up_compute.cpp", p.gate_up_cores, options, true, p.gate_up_full_sync);
        // (the activation: its kind and its constants - the defaults the code stands for, routed_activation_code - as
        // named compile-time args, common/kernels/expert_activation.hpp)
        auto& activation_args = program.kernels[kc].named_compile_time_args;
        activation_args.emplace_back(kExpertActivationArgName, cfg.activation);
        for (const auto& arg : expert_activation_constant_args(default_expert_activation(cfg.activation))) {
            activation_args.push_back(arg);
        }
        program.kernels[kr].common_runtime_args =
            head_xy;  // (the down chain heads' xy: the same on every gate/up core)
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t j = 0; j < p.gate_up_cores_per_weight_slot; ++j) {
                const uint32_t ci = p.gate_up_core_index(r, j);
                const CoreCoord gc = p.gate_up_cores[ci];
                // (the core's column group; with the K split core j of the slot is K part j % k_split of group j /
                // k_split)
                const uint32_t cg_ = r * p.column_groups_per_weight_slot + j / p.gate_up_k_split;
                Args a;
                // the grant counter's semaphore id, column group, chain heads, GATH, h_all, head xy
                a.lit(GRANT)
                    .lit(cg_ | (part_of(ci) << 16))
                    .lit(head_xy.size())
                    .lit(GATH)
                    .a(FlatAddr::Arena, p.down_h_offset);
                if (x_noc1) {  // (FLAT_X_NOC1: the x ring and the successor, RT 5 / 6)
                    a.a(FlatAddr::Arena, p.x_ring_offset).lit(xlink[ci].succ0);
                }
                a.cat(dyn);
                // the gate/up weight reads (gate_up_weight_read.hpp, on this core's NCRISC): weights, bank, this core's
                // first block (block j of its slot's region, which is the whole of bank r's), chunk bytes, landing ring
                // (the arena's start)
                Args gw;
                gw.a(FlatAddr::GateUp)
                    .lit(r)
                    .lit(j * p.weight_block_tiles * w_tile)
                    .lit(p.gate_up_cores_per_weight_slot * p.weight_block_tiles * w_tile)
                    .a(FlatAddr::Arena, 0);
                if (KS > 1) {  // (the K split: the partner's xy, after the schedule args)
                    a.lit(pk(p.gate_up_cores[ci ^ 1]));
                }
                add_rt(kr, gc, a);
                // x ring, predecessor (+ its free word's sem), successor, relay + this core's word there
                Args f;
                if (x_hmcast) {  // (FLAT_X_HMCAST: freed blocks to both helpers - RT 4 helper 0, RT 1 helper 1)
                    f.a(FlatAddr::Arena, p.x_ring_offset)
                        .lit(pk(p.relay_cores[NR + 1]))
                        .lit(SFREE)
                        .lit(0)
                        .lit(pk(p.relay_cores[NR]))
                        .a(FlatAddr::Arena, p.relay_landing_offset + 4 * ci);
                } else {
                    f.a(FlatAddr::Arena, p.x_ring_offset)
                        .lit(xlink[ci].pred)
                        .lit(SFREE)
                        .lit(xlink[ci].succ0)
                        .lit(pk(p.relay_cores[p.rectangle_of(gc)]))
                        .a(FlatAddr::Words,
                           x_mcast ? 4 * rect_index[ci] : 4 * part_of(ci));  // (a snake head: its word)
                }
                f.cat(gw);
                if (std::getenv("FLAT_BANK_PACE") != nullptr) {  // (MEASUREMENT: the bank pacing args, RT 11..)
                    f.a(FlatAddr::Arena, p.arena_tiles * 2048 - 2048).lit(j).lit(p.gate_up_cores_per_weight_slot);
                    for (uint32_t k = 0; k < p.gate_up_cores_per_weight_slot; ++k) {
                        f.lit(pk(p.gate_up_cores[p.gate_up_core_index(r, k)]));
                    }
                }
                add_rt(k_x_forwarder, gc, f);
                set_runtime_args(
                    program.kernels[kc], gc, std::vector<uint32_t>{(cg_ * p.units_per_core) & 1u, part_of(ci)});
            }
        }
    }

    // down cores, one kernel set per column width
    std::map<uint32_t, std::vector<uint32_t>> dgroups;
    for (uint32_t d = 0; d < ND; ++d) {
        dgroups[p.down_columns_per_core[d]].push_back(d);
    }
    for (const auto& [pw, ds] : dgroups) {
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(pw, It), nblk = It / kd, slot = kd * pw;
        const uint32_t ring = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * nblk)), out = MT * pw;
        std::vector<CoreCoord> cores;
        for (uint32_t d : ds) {
            cores.push_back(p.down_cores[d]);
        }
        // row-major y written from the NCRISC on its NOC (down_weight_reader.cpp) instead of the BRISC, whose NOC
        // carries the h chain: bfp8 x + bf16 h at M 512 / 2048 / 5120 -9 / -9 / -11%, bfp8 / bfp8 -4 / -1 / -0%; +1%
        // (~0.4 us) at M <= 64. The h chain / y writes (BRISC) on NOC1, the down-weight reads (NCRISC) on NOC0.
        // (MEASUREMENT FLAT_Y_BRISC=1: row-major y from the down BRISC - down_core_writer.cpp - not the NCRISC)
        const bool y_br = yrm && std::getenv("FLAT_Y_BRISC") && std::getenv("FLAT_Y_BRISC")[0] == '1';
        const bool y_nc = yrm && !y_br;
        TT_FATAL(
            !cfg.cmb_rt || y_nc || y_br, "flat_routed_expert: a combine overlap writes y row-major from a down RISC");
        // the y writer's (down_weight_reader) own args: down weights, bank, rotation, the schedule args, y, column 0;
        // then its writer index
        const uint32_t w_widx = 3 + static_cast<uint32_t>(dyn.v.size()) + 2;
        // the column width's: the row-major out CB's row tiles, the down weight ring's blocks, the columns, the K tiles
        // and the tiles of a weight block
        const Options down_options = with(
            options,
            {{"y_row_major_rows", yrm ? yrm_rows(pw) : 0u},
             {"down_weight_ring_blocks", ring},
             {"down_columns", pw},
             {"down_k_block_tiles", kd},
             {"down_block_tiles", slot}});
        // (MEASUREMENT ONLY, FLAT_DN_NOC_SWAP=1: the down-weight reads (NCRISC) on NOC1, the h chain / y writes (BRISC)
        // on NOC0 - each RISC still owns one NOC (dedicated mode), only which)
        const bool dn_swap = std::getenv("FLAT_DN_NOC_SWAP") != nullptr && std::getenv("FLAT_DN_NOC_SWAP")[0] == '1';
        const auto kr =
            dm("down_core_writer.cpp",
               cores,
               DataMovementProcessor::RISCV_0,
               dn_swap ? NOC::NOC_0 : NOC::NOC_1,
               with_added(
                   y_br ? writer_options(down_options, 17 + 2) : down_options,
                   {{"h_all_cb", 2},
                    {"h_all_tiles", p.down_h_buffer_tiles},
                    {"h_pieces", H_PIECES},
                    {"out_cb", 16},
                    {"out_tiles", out}}));
        const auto kw =
            dm("down_weight_reader.cpp",
               cores,
               DataMovementProcessor::RISCV_1,
               dn_swap ? NOC::NOC_1 : NOC::NOC_0,
               with_added(
                   y_br ? down_options : writer_options(down_options, w_widx),
                   {{"down_weight_cb", 1},
                    {"weight_tile_bytes", w_tile},
                    {"h_pieces", H_PIECES},
                    {"h_all_tiles", p.down_h_buffer_tiles},
                    {"down_weight_reads_per_barrier",
                     std::getenv("FLAT_DW_BATCH") ? uint32_t(std::atoi(std::getenv("FLAT_DW_BATCH"))) : DW_BATCH}}));
        program.kernels[kr].common_runtime_args = gu_xy;  // (the gate/up cores' xy: the same on every down core)
        // (MEASUREMENT FLAT_Y_NOC0=1 with FLAT_Y_BRISC=1: both down data movement kernels in dynamic NoC mode - every
        // DM kernel of a core must agree - the BRISC's y writes on NOC0, its h chain still on NOC1)
        if (y_br && std::getenv("FLAT_Y_NOC0") && std::getenv("FLAT_Y_NOC0")[0] == '1') {
            for (const auto k : {kr, kw}) {
                std::get<DataMovementConfigDescriptor>(program.kernels[k].config).noc_mode = NOC_MODE::DM_DYNAMIC_NOC;
            }
        }
        const bool h_noc0 = std::getenv("FLAT_H_NOC0") && std::getenv("FLAT_H_NOC0")[0] == '1';
        uint32_t h_args = 0;
        const auto kc = cp("down_compute.cpp", cores, down_options, cfg.down_fp32, cfg.down_fp32);
        for (uint32_t d : ds) {
            const CoreCoord dc = p.down_cores[d];
            const uint32_t pred =
                p.down_chain_predecessor.contains(d) ? pk(p.down_cores[p.down_chain_predecessor.at(d)]) : 0;
            const uint32_t succ =
                p.down_chain_successor.contains(d) ? pk(p.down_cores[p.down_chain_successor.at(d)]) : 0;
            Args a;
            a.a(FlatAddr::Arena, p.down_h_offset)
                .lit(pred)
                .lit(succ)
                .lit(coord_xy)
                .lit(d == 0 ? 1 : 0)
                .lit(ngu)
                .a(FlatAddr::Y)
                .lit(p.down_first_columns[d])
                .a(FlatAddr::Done)
                .lit(d)
                .cat(dyn);
            if (y_br) {
                TT_FATAL(a.v.size() == 17, "flat_routed_expert: down writer args {} (17 before y)", a.v.size());
                a.a(FlatAddr::Y).lit(p.down_first_columns[d]);
                a = add_writer_rt(kr, dc, a, 19);
            }
            add_rt(kr, dc, a);
            Args w;
            w.a(FlatAddr::Down)
                .lit(p.down_bank_pattern[d])
                .lit(p.down_weight_slot[d] * p.down_weight_region_bytes)
                .cat(dyn);
            if (y_nc) {
                w.a(FlatAddr::Y).lit(p.down_first_columns[d]);
            }
            if (h_noc0) {  // (MEASUREMENT FLAT_H_NOC0: the h chain's args on the NCRISC, at zz_h_args)
                Args wf = y_nc ? add_writer_rt(kw, dc, w, w_widx) : w;
                if (h_args == 0) {
                    h_args = wf.v.size();
                }
                TT_FATAL(h_args == wf.v.size(), "FLAT_H_NOC0: reader args differ in size");
                wf.a(FlatAddr::Arena, p.down_h_offset).lit(pred).lit(succ);
                add_rt(kw, dc, wf);
            } else {
                add_rt(kw, dc, y_nc ? add_writer_rt(kw, dc, w, w_widx) : w);
            }
            set_runtime_args(program.kernels[kc], dc, std::vector<uint32_t>{0});
        }
        program.kernels[kw].named_compile_time_args.emplace_back("zz_h_args", h_args);  // (FLAT_H_NOC0)
    }

    // ---- semaphores, CBs ----
    const auto arena_cores = p.arena_cores();
    const auto all_crs = rect_ranges(arena_cores);
    // semaphore ids 0..15 on every arena core, initial value 0 (the ids the kernels take above: GRANT, DATA, GO, ...):
    // the flat expert is the first fragment of its program, no worker semaphore on these cores precedes them
    TT_FATAL(
        std::none_of(
            program.semaphores.begin(),
            program.semaphores.end(),
            [&](const SemaphoreDescriptor& semaphore) {
                return semaphore.core_type == tt::CoreType::WORKER && semaphore.core_ranges.intersects(all_crs);
            }),
        "flat_routed_expert: a semaphore already on the flat expert's cores (its ids 0..15 are fixed)");
    for (uint32_t semaphore_id = 0; semaphore_id < 16; ++semaphore_id) {
        program.semaphores.push_back(
            SemaphoreDescriptor{.id = semaphore_id, .core_ranges = all_crs, .initial_value = 0});
    }
    const Buffer& arena = *t.arena.buffer();
    auto arena_cb = [&](uint8_t idx,
                        uint32_t off,
                        uint32_t size,
                        const std::vector<CoreCoord>& cores,
                        tt::DataFormat fmt,
                        uint32_t page) {
        // (every arena-backed CB must lie inside the arena: one past its end overlaps whatever L1 sits above it)
        TT_FATAL(
            off + size <= arena.aligned_size_per_bank(),
            "flat_routed_expert: CB {} at {} + {} B runs past the {} B arena",
            idx,
            off,
            size,
            arena.aligned_size_per_bank());
        CBDescriptor circular_buffer{.total_size = size, .core_ranges = rect_ranges(cores)};
        circular_buffer.format_descriptors.push_back(
            CBFormatDescriptor{.buffer_index = idx, .data_format = fmt, .page_size = page});
        circular_buffer.buffer = const_cast<Buffer*>(&arena);
        circular_buffer.address_offset = off;
        program.cbs.push_back(std::move(circular_buffer));
    };
    const auto wf = w_format(cfg.weights_bf8);
    const auto bfp8 = tt::DataFormat::Bfp8_b;
    const auto xf = cfg.layout.x_bf16 ? tt::DataFormat::Float16_b : bfp8;  // (x after the tilize)
    const auto hf = cfg.layout.h_bf16 ? tt::DataFormat::Float16_b : bfp8;  // (h after gate/up)
    // the down output CB in the arena's out region (bytes = the bfp8 double block): bfp8 tiles, or with row-major y
    // bf16 row tiles of PCD pages each (as many whole row tiles as the region holds: MT for MT <= 16)
    auto out_cb = [&](const std::vector<CoreCoord>& cores, uint32_t pw, uint32_t bytes) {
        if (!yrm) {
            arena_cb(16, p.down_output_offset, bytes, cores, bfp8, kBf8Tile);
            return;
        }
        TT_FATAL(yrm_rows(pw) >= 1, "flat_routed_expert: row-major y: no room for one row tile");
        arena_cb(16, p.down_output_offset, yrm_rows(pw) * pw * 2048, cores, tt::DataFormat::Float16_b, 2048);
    };
    // (the read / tilize CBs on the helper relays only: the primaries read nothing - their arena there is free)
    const std::vector<CoreCoord> helper_relays(p.relay_cores.begin() + NR, p.relay_cores.end());
    arena_cb(0, 0, kRmChunks * 32 * p.row_segment_bytes, helper_relays, tt::DataFormat::Float16_b, p.row_segment_bytes);
    arena_cb(1, p.super_block_offset, kSbSlots * MT * p.super_block_tiles * x_tile, helper_relays, xf, x_tile);
    arena_cb(1, 0, p.gate_up_weight_ring_blocks * p.weight_block_tiles * w_tile, p.gate_up_cores, wf, w_tile);
    arena_cb(0, p.x_ring_offset, x_ring_bytes, p.gate_up_cores, xf, x_tile);
    arena_cb(3, p.h_local_offset, p.down_h_buffers * MT * p.h_tiles_per_core * h_tile, p.gate_up_cores, hf, h_tile);
    arena_cb(16, p.pack_cb_offset, 2048, p.gate_up_cores, tt::DataFormat::Float16_b, 2048);
    if (KS > 1) {  // (the K split's partials: out, in (the partner writes it), own - bf16 tile pairs)
        const uint32_t pb = p.partial_slots * 2 * 2048, pa = (pb + 2047) / 2048 * 2048;
        arena_cb(4, p.partial_offset, pb, p.gate_up_cores, tt::DataFormat::Float16_b, 2048);
        arena_cb(5, p.partial_offset + pa, pb, p.gate_up_cores, tt::DataFormat::Float16_b, 2048);
        arena_cb(8, p.partial_offset + 2 * pa, pb, p.gate_up_cores, tt::DataFormat::Float16_b, 2048);
    }
    arena_cb(2, p.down_h_offset, p.down_h_buffers * p.down_h_buffer_tiles * h_tile, p.down_cores, hf, h_tile);
    for (const auto& [pw, ds] : dgroups) {
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(pw, It);
        const uint32_t k_blocks = It / kd;  // (kd divides It)
        const uint32_t ring = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * k_blocks));
        std::vector<CoreCoord> cores;
        for (uint32_t d : ds) {
            cores.push_back(p.down_cores[d]);
        }
        arena_cb(1, 0, ring * kd * pw * w_tile, cores, wf, w_tile);
        out_cb(cores, pw, 2 * MT * pw * kBf8Tile);
    }
    // (meta and the dynamic counts: one offset on every arena core, past every role's own bytes - the plan's sizes)
    TT_FATAL(
        meta_bytes == p.schedule_page_bytes && 4 * dyn_half == p.dynamic_counts_bytes,
        "flat_routed_expert: CB 6 / 7 sizes {} / {} B differ from the plan's {} / {} B",
        meta_bytes,
        4 * dyn_half,
        p.schedule_page_bytes,
        p.dynamic_counts_bytes);
    // (on the cores that run kernels: the idle / spare cores' arena is free - FlatRoutedExpertPlan::free_l1)
    const auto work_cores = p.work_cores();
    arena_cb(6, p.schedule_page_offset, meta_bytes, work_cores, tt::DataFormat::UInt32, meta_bytes);
    arena_cb(7, p.dynamic_counts_offset, 4 * dyn_half, work_cores, tt::DataFormat::UInt32, 4 * dyn_half);
    return sv;
}

std::array<uint32_t, static_cast<size_t>(FlatAddr::Count)> flat_source_addresses(const FlatRoutedExpertInputs& t) {
    std::array<uint32_t, static_cast<size_t>(FlatAddr::Count)> addr{};
    addr[size_t(FlatAddr::X)] = t.x.buffer()->address();
    addr[size_t(FlatAddr::Y)] = t.output.buffer()->address();
    addr[size_t(FlatAddr::Counts)] = t.counts.buffer()->address();
    addr[size_t(FlatAddr::Regions)] = t.regions.buffer()->address();
    addr[size_t(FlatAddr::Ids)] = t.global_expert_ids.buffer()->address();
    addr[size_t(FlatAddr::GateUp)] = t.gate_up_weights.buffer()->address();
    addr[size_t(FlatAddr::Down)] = t.down_weights.buffer()->address();
    addr[size_t(FlatAddr::Done)] = t.done_words.buffer()->address();
    addr[size_t(FlatAddr::Arena)] = t.arena.buffer()->address();
    addr[size_t(FlatAddr::Words)] = t.words.buffer()->address();
    addr[size_t(FlatAddr::TokenIndex)] = t.token_index ? t.token_index->buffer()->address() : 0;
    return addr;
}

FlatRoutedExpertConfig with_combine_overlap(FlatRoutedExpertConfig cfg, const FlatRoutedExpertPlan& plan, bool y_l1) {
    cfg.y_row_major = true;
    // (the writers report local experts in slot order, with cumulative counts: combine_done.hpp)
    cfg.cmb_rt = 48 + static_cast<uint32_t>(plan.gate_up_cores.size()) + 2 * cfg.experts_per_chip;
    cfg.y_l1 = y_l1;
    return cfg;
}

void set_flat_combine_report(
    tt::tt_metal::ProgramDescriptor& program,
    const FlatProgramHandles& handles,
    const FlatRoutedExpertConfig& cfg,
    const FlatCombineReport& report) {
    TT_FATAL(cfg.cmb_rt > 0, "flat_routed_expert: set_flat_combine_report on a program built without cmb_rt");
    TT_FATAL(
        report.l1_args.size() <= kFlatYL1Args,
        "flat_routed_expert: {} L1 hand-off args > {}",
        report.l1_args.size(),
        kFlatYL1Args);
    TT_FATAL(cfg.y_l1 || report.l1_args.empty(), "flat_routed_expert: L1 hand-off args without y_l1");
    auto args_of = [&](tt::tt_metal::KernelHandle k, const CoreCoord& c) -> std::vector<uint32_t>& {
        for (auto& [core, a] : program.kernels[k].runtime_args) {
            if (core == c) {
                return a;
            }
        }
        TT_THROW("flat_routed_expert: writer core {} has no args", c.str());
    };
    // the report + L1 hand-off and the writer index: each writer's own args (y_report_arg on, y_widx_arg)
    uint32_t widx = 0;
    for (const auto& [k, core] : handles.y_writers) {
        auto& a = args_of(k, core);
        TT_FATAL(
            a.size() == handles.y_report_arg + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0),
            "flat_routed_expert: writer core {} has {} args, its report block planned at {}",
            core.str(),
            a.size(),
            handles.y_report_arg);
        const uint32_t r = handles.y_report_arg;
        a[r + 0] = static_cast<uint32_t>(report.collector.x);
        a[r + 1] = static_cast<uint32_t>(report.collector.y);
        a[r + 2] = report.counts_addr;
        a[r + 3] = 0;  // (unused)
        for (uint32_t j = 0; j < report.l1_args.size(); ++j) {
            a[r + kFlatReportArgs + j] = report.l1_args[j];
        }
        if (cfg.y_l1 && !report.l1_args.empty()) {
            a[handles.y_widx_arg] = widx++;
        }
    }
}

std::vector<tt::tt_metal::CoreCoord> flat_y_writers(const FlatRoutedExpertPlan& plan) {
    std::map<uint32_t, std::vector<uint32_t>> dgroups;
    for (uint32_t d = 0; d < plan.down_cores.size(); ++d) {
        dgroups[plan.down_columns_per_core[d]].push_back(d);
    }
    std::vector<tt::tt_metal::CoreCoord> out;
    for (const auto& [pw, ds] : dgroups) {
        for (const uint32_t d : ds) {
            out.push_back(plan.down_cores[d]);
        }
    }
    return out;
}

// MEASUREMENT ONLY (FLAT_PSEUDO_PORTS=P, FLAT_PSEUDO_SLOTS=S, FLAT_PSEUDO_BATCH=B): a pseudo combine on one chip. The
// program is built in the combine's hand-off mode (with_combine_overlap, y_l1): the y writers hand every token row to
// one of P pseudo ports (kernels/zz_pseudo_port.cpp) on free cores (the grid's top rows first, as the real ports sit
// beside the Ethernet cores), into an S-slot injection ring; each port "sends" a row as a NoC write into its own L1.
// Everything in the arena's address range: the writers' words in the down cores' unused arena tail, the ports' rings
// at the arena's start on the port cores (no other buffer there during the call). Returns the extra address patches.
static std::vector<FlatAddrPatch> add_pseudo_combine(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& cfg,
    const FlatRoutedExpertPlan& p,
    const FlatProgramHandles& handles) {
    using namespace tt::tt_metal;
    const uint32_t P = std::atoi(std::getenv("FLAT_PSEUDO_PORTS"));
    const uint32_t S = std::getenv("FLAT_PSEUDO_SLOTS") ? std::atoi(std::getenv("FLAT_PSEUDO_SLOTS")) : 32u;
    const uint32_t B = std::getenv("FLAT_PSEUDO_BATCH") ? std::atoi(std::getenv("FLAT_PSEUDO_BATCH")) : 4u;
    const uint32_t W = static_cast<uint32_t>(handles.y_writers.size());
    TT_FATAL(
        P >= 1 && P <= 32 && S >= 2 && B >= 1 && W >= 1 && W <= 32, "pseudo combine: P {} S {} B {} W {}", P, S, B, W);
    auto al = [](uint32_t n) { return (n + 63) / 64 * 64; };
    const uint32_t row_bytes = p.hidden_tiles * 64, stride = al(row_bytes + 32);
    const uint32_t ring_off = 0, landed_off = al(S * stride), counts_off = landed_off + 256,
                   scratch_off = counts_off + 512, port_end = scratch_off + stride;
    // (the writers' words: the last 16 KB of the arena, which the plan grows by that under FLAT_PSEUDO_PORTS)
    const uint32_t words_off = p.arena_tiles * 2048 - 16384;
    TT_FATAL(
        words_off >= p.dynamic_counts_offset + p.dynamic_counts_bytes, "pseudo combine: no arena tail for the words");
    TT_FATAL(
        port_end <= p.schedule_page_offset,
        "pseudo combine: ports {} past the arena's free range {}",
        port_end,
        p.schedule_page_offset);
    // the ports: free cores, top rows first
    const auto grid = mesh_device.compute_with_storage_grid_size();
    const auto taken = p.arena_cores();
    std::vector<CoreCoord> free_cores;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (std::none_of(taken.begin(), taken.end(), [&](const CoreCoord& c) { return c.x == x && c.y == y; })) {
                free_cores.emplace_back(x, y);
            }
        }
    }
    TT_FATAL(free_cores.size() >= P, "pseudo combine: {} free cores < {} ports", free_cores.size(), P);
    std::vector<CoreCoord> ports(free_cores.begin(), free_cores.begin() + P);
    std::string where;
    for (const auto& c : ports) {
        where += c.str() + " ";
    }
    log_info(
        tt::LogOp,
        "pseudo combine: {} ports {}({} slots of {} B, grant batch {}), {} writers",
        P,
        where,
        S,
        stride,
        B,
        W);
    auto noc_xy = [&](const CoreCoord& c) {
        const auto v = mesh_device.worker_core_from_logical_core(c);
        return static_cast<uint32_t>(v.x) | static_cast<uint32_t>(v.y) << 16;
    };
    // the writers' report + hand-off args (the address args patched below)
    FlatCombineReport report;
    const auto v0 = mesh_device.worker_core_from_logical_core(ports[0]);
    report.collector = CoreCoord(v0.x, v0.y);
    report.counts_addr = 0;
    // (arg 4, the trailer writers: FLAT_PSEUDO_TRAILERS=0 - the column-0 writer writes every trailer; else all W)
    const bool spread = !(std::getenv("FLAT_PSEUDO_TRAILERS") && std::getenv("FLAT_PSEUDO_TRAILERS")[0] == '0');
    report.l1_args = {P, stride, 0, 0, spread ? W : 0u, noc_xy(ports[0]), 0, 256};
    for (uint32_t d = 0; d < P; ++d) {
        const auto v = mesh_device.worker_core_from_logical_core(ports[d]);
        for (uint32_t a : {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), 0u, S, 0u}) {
            report.l1_args.push_back(a);
        }
    }
    set_flat_combine_report(desc, handles, cfg, report);
    std::vector<FlatAddrPatch> patches;
    const uint32_t r = handles.y_report_arg, l1 = r + kFlatReportArgs;
    for (const auto& [k, core] : handles.y_writers) {
        patches.push_back({k, core, r + 2, FlatAddr::Arena, counts_off});
        patches.push_back({k, core, l1 + 3, FlatAddr::Arena, words_off});
        for (uint32_t d = 0; d < P; ++d) {
            const uint32_t at = l1 + 8 + 5 * d;
            patches.push_back({k, core, at + 2, FlatAddr::Arena, ring_off});
            patches.push_back({k, core, at + 4, FlatAddr::Arena, landed_off});
        }
    }
    // the port kernel and its semaphores (0: the gate on port 0, 1: release / done)
    KernelDescriptor kd;
    kd.kernel_source = std::string(KDIR) + "zz_pseudo_port.cpp";
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = rect_ranges(ports);
    kd.opt_level = KernelBuildOptLevel::O2;
    kd.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
    const auto kp = add_kernel(desc, std::move(kd));
    for (uint32_t q = 0; q < P; ++q) {
        // (FLAT_PSEUDO_SEND=0: the ports send nothing)
        const bool send = !(std::getenv("FLAT_PSEUDO_SEND") && std::getenv("FLAT_PSEUDO_SEND")[0] == '0');
        // (arg 12, the grant batch; with pull grants 0x80000000 | batch: the port only publishes its grant count)
        const bool pull = std::getenv("FLAT_PSEUDO_PULL") && std::getenv("FLAT_PSEUDO_PULL")[0] == '1';
        std::vector<uint32_t> a = {
            0,
            0,
            0,
            0,
            q,
            P,
            W,
            S,
            stride,
            send ? row_bytes + 32 : 0u,
            0,
            cfg.experts_per_chip,
            pull ? (0x80000000u | B) : B};
        for (const auto& c : ports) {
            a.push_back(noc_xy(c));
        }
        for (const auto& [k, core] : handles.y_writers) {
            a.push_back(noc_xy(core));
        }
        set_runtime_args(desc.kernels[kp], ports[q], a);
        patches.push_back({kp, ports[q], 0, FlatAddr::Arena, ring_off});
        patches.push_back({kp, ports[q], 1, FlatAddr::Arena, landed_off});
        patches.push_back({kp, ports[q], 2, FlatAddr::Arena, counts_off});
        patches.push_back({kp, ports[q], 3, FlatAddr::Arena, scratch_off});
        patches.push_back({kp, ports[q], 10, FlatAddr::Arena, words_off});
    }
    for (uint32_t id : {0u, 1u}) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = rect_ranges(ports), .initial_value = 0});
    }
    return patches;
}

// MEASUREMENT ONLY (FLAT_PSEUDO_PORTS=P with FLAT_PSEUDO_TILES=1, FLAT_PSEUDO_SLOTS=S row tiles a port (4),
// FLAT_PSEUDO_WORK=cycles a row tile (0)): the tile hand-off. The down cores keep tile y (bfp8, custom_mm); their BRISC
// writers hand each row tile's tiles to port row_tile % P (kernels/zz_pseudo_tile_port.cpp) instead of DRAM. Returns
// the extra address patches.
static std::vector<FlatAddrPatch> add_pseudo_tile_combine(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& /*cfg*/,
    const FlatRoutedExpertPlan& p) {
    using namespace tt::tt_metal;
    const uint32_t P = std::atoi(std::getenv("FLAT_PSEUDO_PORTS"));
    const uint32_t S = std::getenv("FLAT_PSEUDO_SLOTS") ? std::atoi(std::getenv("FLAT_PSEUDO_SLOTS")) : 4u;
    const uint32_t WORK = std::getenv("FLAT_PSEUDO_WORK") ? std::atoi(std::getenv("FLAT_PSEUDO_WORK")) : 0u;
    const uint32_t W = static_cast<uint32_t>(p.down_cores.size());
    auto al = [](uint32_t n) { return (n + 63) / 64 * 64; };
    // (y: bfp8 tiles; FLAT_PSEUDO_TBYTES=2048 - bf16-sized tiles, timing only)
    const uint32_t kYTile = std::getenv("FLAT_PSEUDO_TBYTES") ? std::atoi(std::getenv("FLAT_PSEUDO_TBYTES")) : 1088u;
    const uint32_t stride = p.hidden_tiles * kYTile;
    TT_FATAL(stride % 64 == 0, "pseudo tile combine: slot stride {}", stride);
    // (FLAT_PSEUDO_FWD=1: each port forwards (P - 1) x 32 / P rows a row tile to the others, timing only)
    // (FLAT_PSEUDO_FWD=n > 1: n rows a row tile instead - rows ordered by destination, only the boundary tiles split)
    const uint32_t fwd_env = std::getenv("FLAT_PSEUDO_FWD") ? std::atoi(std::getenv("FLAT_PSEUDO_FWD")) : 0u;
    const bool fwd = fwd_env != 0;
    const uint32_t row_bytes = p.hidden_tiles * 64;
    const uint32_t ring_off = 0, landed_off = al(S * stride), fwd_off = landed_off + 256,
                   port_end = fwd_off + al(row_bytes);
    const uint32_t words_off = p.arena_tiles * 2048 - 16384;
    TT_FATAL(P >= 2 && P <= 32 && S >= 1 && W <= 32, "pseudo tile combine: P {} S {} W {}", P, S, W);
    TT_FATAL(
        port_end <= p.schedule_page_offset, "pseudo tile combine: ports {} past {}", port_end, p.schedule_page_offset);
    TT_FATAL(words_off >= p.dynamic_counts_offset + p.dynamic_counts_bytes, "pseudo tile combine: no arena tail");
    const auto grid = mesh_device.compute_with_storage_grid_size();
    const auto taken = p.arena_cores();
    std::vector<CoreCoord> ports;
    for (uint32_t y = 0; y < grid.y && ports.size() < P; ++y) {
        for (uint32_t x = 0; x < grid.x && ports.size() < P; ++x) {
            if (std::none_of(taken.begin(), taken.end(), [&](const CoreCoord& c) { return c.x == x && c.y == y; })) {
                ports.emplace_back(x, y);
            }
        }
    }
    TT_FATAL(ports.size() == P, "pseudo tile combine: {} free cores < {} ports", ports.size(), P);
    auto noc_xy = [&](const CoreCoord& c) {
        const auto v = mesh_device.worker_core_from_logical_core(c);
        return static_cast<uint32_t>(v.x) | static_cast<uint32_t>(v.y) << 16;
    };
    log_info(tt::LogOp, "pseudo tile combine: {} ports, {} row-tile slots of {} B, work {} cycles", P, S, stride, WORK);
    std::vector<FlatAddrPatch> patches;
    // the down writers' args from 17 on (down_core_writer.cpp)
    uint32_t found = 0;
    for (uint32_t k = 0; k < desc.kernels.size(); ++k) {
        if (desc.kernels[k].kernel_source.find("down_core_writer.cpp") == std::string::npos) {
            continue;
        }
        for (auto& [core, a] : desc.kernels[k].runtime_args) {
            TT_FATAL(
                a.size() == 17, "pseudo tile combine: down writer {} has {} args, 17 expected", core.str(), a.size());
            for (uint32_t v : {P, S, stride, 0u, 0u, 0u}) {
                a.push_back(v);
            }
            for (const auto& c : ports) {
                a.push_back(noc_xy(c));
            }
            patches.push_back({static_cast<KernelHandle>(k), core, 17 + 3, FlatAddr::Arena, words_off});
            patches.push_back({static_cast<KernelHandle>(k), core, 17 + 4, FlatAddr::Arena, ring_off});
            patches.push_back({static_cast<KernelHandle>(k), core, 17 + 5, FlatAddr::Arena, landed_off});
            ++found;
        }
    }
    TT_FATAL(found == W, "pseudo tile combine: {} down writers, {} down cores", found, W);
    KernelDescriptor kd;
    kd.kernel_source = std::string(KDIR) + "zz_pseudo_tile_port.cpp";
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = rect_ranges(ports);
    kd.opt_level = KernelBuildOptLevel::O2;
    // (FLAT_PSEUDO_PORT_NOC1=1: the ports on NOC1 - their grants and forwarding)
    const bool port_noc1 = std::getenv("FLAT_PSEUDO_PORT_NOC1") && std::getenv("FLAT_PSEUDO_PORT_NOC1")[0] == '1';
    kd.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = port_noc1 ? NOC::NOC_1 : NOC::NOC_0,
        .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
    const auto kp = add_kernel(desc, std::move(kd));
    for (uint32_t q = 0; q < P; ++q) {
        std::vector<uint32_t> a = {0, q, P, W, S, 0, WORK};
        for (const auto& c : ports) {
            a.push_back(noc_xy(c));
        }
        for (const auto& c : p.down_cores) {  // (writer index = the down core's index: down_core_writer arg 9)
            a.push_back(noc_xy(c));
        }
        const uint32_t tail = static_cast<uint32_t>(a.size());
        for (uint32_t v : {0u, stride, fwd_env > 1 ? fwd_env : (fwd ? 32 * (P - 1) / P : 0u), row_bytes, 0u}) {
            a.push_back(v);
        }
        patches.push_back({kp, ports[q], tail, FlatAddr::Arena, ring_off});
        patches.push_back({kp, ports[q], tail + 4, FlatAddr::Arena, fwd_off});
        set_runtime_args(desc.kernels[kp], ports[q], a);
        patches.push_back({kp, ports[q], 0, FlatAddr::Arena, landed_off});
        patches.push_back({kp, ports[q], 5, FlatAddr::Arena, words_off});
    }
    for (uint32_t id : {0u, 1u, 2u}) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = rect_ranges(ports), .initial_value = 0});
    }
    return patches;
}

FlatRoutedExpertProgramFactory::cached_mesh_workload_t FlatRoutedExpertProgramFactory::create_mesh_workload(
    const FlatRoutedExpertParams& cfg,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const FlatRoutedExpertInputs& t,
    Tensor& /*output*/) {
    auto& mesh_device = *t.x.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& range : tensor_coords.ranges()) {
        // (every chip's program is the same: one program for the range)
        tt::tt_metal::ProgramDescriptor desc;
        const auto& plan = *flat_routed_expert_plan(mesh_device, cfg);
        // (MEASUREMENT ONLY: FLAT_PSEUDO_PORTS=P - a pseudo combine, add_pseudo_combine)
        const bool pseudo = std::getenv("FLAT_PSEUDO_PORTS") && std::atoi(std::getenv("FLAT_PSEUDO_PORTS")) > 0;
        const bool pseudo_tiles =
            pseudo && std::getenv("FLAT_PSEUDO_TILES") && std::getenv("FLAT_PSEUDO_TILES")[0] == '1';
        const auto cfg_used = pseudo && !pseudo_tiles ? with_combine_overlap(cfg, plan, true) : cfg;
        auto handles = add_flat_routed_expert_program(desc, mesh_device, cfg_used, plan, t);
        if (pseudo) {
            for (const auto& patch : pseudo_tiles ? add_pseudo_tile_combine(desc, mesh_device, cfg_used, plan)
                                                  : add_pseudo_combine(desc, mesh_device, cfg_used, plan, handles)) {
                handles.patches.push_back(patch);
            }
        }
        // (the args stay runtime args: every address arg is rewritten on a hit, the descriptor holds offsets only)
        ProgramAddresses addresses;
        for (const auto& patch : handles.patches) {
            addresses.args.push_back(ProgramAddresses::AddressArg{
                .kernel = patch.kernel,
                .common = false,
                .core = patch.core,
                .index = patch.index,
                .source = static_cast<uint32_t>(patch.src),
                .offset = patch.offset});
        }
        addresses.arena_cbs = arena_backed_cbs(desc, t.arena.buffer());
        tt::tt_metal::Program program(desc);
        write_program_addresses(program, addresses, flat_source_addresses(t), t.arena.buffer());
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(addresses));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void FlatRoutedExpertProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached, const FlatRoutedExpertParams&, const FlatRoutedExpertInputs& t, Tensor&) {
    const auto sources = flat_source_addresses(t);
    for (auto& [range, sv] : cached.shared_variables) {
        write_program_addresses(cached.workload.get_programs().at(range), sv, sources, t.arena.buffer());
    }
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
