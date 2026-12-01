// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <set>
#include <tracy/Tracy.hpp>
#include "flat_routed_expert_program_factory.hpp"

#include "flat_routed_expert_plan.hpp"
#include "flat_features.hpp"
#include <internal/drisc_service/client.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/allocator.hpp>

namespace {
// svc_down: the down weights through the DRISC service (internal/drisc_service), every down core its own device seat.
// Kept attached across programs for a mesh device; detached at its close. Control pages: C x 64 B reserved on every L1
// bank (an interleaved buffer held here), client c's at base + 64 c, so the service's heartbeat never lands in L1
// someone else owns.
namespace ds = tt::tt_metal::internal::drisc_service;
struct SvcDown {
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> pages;
    std::vector<std::unique_ptr<ds::Client>> clients;
    std::vector<tt::tt_metal::CoreCoord> down_cores;  // (the plan's, the key)
    std::vector<ds::DeviceSeat> seat;                 // per down core
    std::vector<uint32_t> page_addr;                  // per down core
};
std::map<std::pair<const void*, std::string>, std::shared_ptr<SvcDown>>& svc_held() {
    static std::map<std::pair<const void*, std::string>, std::shared_ptr<SvcDown>> m;
    return m;
}
uint32_t drisc_env(const char* name, uint32_t dflt);
// (key: which cores - "down" or "gate_up"; each key its own clients and control pages)
std::shared_ptr<SvcDown> svc_seats_for(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const std::string& key,
    const std::vector<tt::tt_metal::CoreCoord>& down_cores,
    const std::vector<uint32_t>& down_bank,
    uint32_t banks) {
    auto& held = svc_held()[{&mesh_device, key}];
    if (held && held->down_cores == down_cores) {
        return held;
    }
    held.reset();  // (another plan's down cores: detach those seats first)
    auto h = std::make_shared<SvcDown>();
    h->down_cores = down_cores;
    std::vector<std::vector<uint32_t>> in_bank(banks);
    for (uint32_t d = 0; d < down_cores.size(); ++d) {
        in_bank[down_bank[d]].push_back(d);
    }
    uint32_t most = 0;
    for (const auto& v : in_bank) {
        most = std::max<uint32_t>(most, v.size());
    }
    const uint32_t C = (most + 1) / 2;  // clients: each holds one slot on both seats of every bank
    const uint32_t nb = mesh_device.allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
    h->pages = tt::tt_metal::distributed::MeshBuffer::create(
        tt::tt_metal::distributed::ReplicatedBufferConfig{.size = 64ull * nb * C},
        tt::tt_metal::distributed::DeviceLocalBufferConfig{
            .page_size = 64, .buffer_type = tt::tt_metal::BufferType::L1},
        &mesh_device);
    const uint32_t base = static_cast<uint32_t>(h->pages->address());
    {  // (zero every page on every chip: a stale done_count would read as completions)
        std::vector<uint32_t> zeros(16ull * nb * C, 0);
        for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device.shape())) {
            tt::tt_metal::distributed::WriteShard(mesh_device.mesh_command_queue(), h->pages, zeros, coord, true);
        }
    }
    // spare cores for seats no down core takes (each seat needs a page of its own)
    std::set<std::pair<uint32_t, uint32_t>> used;
    for (const auto& c : down_cores) {
        used.insert({c.x, c.y});
    }
    std::vector<tt::tt_metal::CoreCoord> spare;
    const auto g = mesh_device.compute_with_storage_grid_size();
    for (uint32_t y = 0; y < g.y; ++y) {
        for (uint32_t x = 0; x < g.x; ++x) {
            if (!used.contains({x, y})) {
                spare.emplace_back(x, y);
            }
        }
    }
    uint32_t next_spare = 0;
    h->seat.resize(down_cores.size());
    h->page_addr.resize(down_cores.size());
    auto& cluster = ds::metal_umd_cluster();
    std::vector<uint32_t> all_banks(banks);
    for (uint32_t b = 0; b < banks; ++b) {
        all_banks[b] = b;
    }
    for (uint32_t c = 0; c < C; ++c) {
        std::map<std::pair<uint32_t, uint32_t>, std::pair<tt::tt_metal::CoreCoord, int>> who;  // (bank, noc) -> core, d
        for (uint32_t b = 0; b < banks; ++b) {
            for (uint32_t noc = 0; noc < 2; ++noc) {
                const uint32_t i = 2 * c + noc;
                if (i < in_bank[b].size()) {
                    who[{b, noc}] = {down_cores[in_bank[b][i]], int(in_bank[b][i])};
                } else {
                    who[{b, noc}] = {spare.at(next_spare++), -1};
                }
            }
        }
        auto page = [&](uint32_t bank, uint32_t noc) -> std::optional<ds::abi::NocEndpoint> {
            const auto v = mesh_device.worker_core_from_logical_core(who.at({bank, noc}).first);
            return ds::abi::NocEndpoint{base + 64ull * c, static_cast<uint32_t>((v.y << 6) | v.x)};
        };
        // every chip of the mesh: the same fragment runs on each, so each chip's seats must look the same to it
        bool first_chip = true;
        for (auto* dev : mesh_device.get_devices()) {
            h->clients.push_back(std::make_unique<ds::Client>(
                cluster, dev->id(), all_banks, ds::runtime_root(), ds::IssuePath::Window, page));
            for (const auto& [bn, cd] : who) {
                if (cd.second < 0) {
                    continue;
                }
                const auto st = h->clients.back()->seat(bn.first, bn.second).device_seat();
                if (first_chip) {
                    h->seat[cd.second] = st;
                    h->page_addr[cd.second] = base + 64 * c;
                } else {
                    const auto& s0 = h->seat[cd.second];
                    TT_FATAL(
                        st.drisc_x == s0.drisc_x && st.drisc_y == s0.drisc_y &&
                            st.command_queue_addr == s0.command_queue_addr && st.doorbell_addr == s0.doorbell_addr &&
                            st.bank_noc_xy_addr == s0.bank_noc_xy_addr,
                        "flat svc_down: chip {}'s seat for bank {} NoC {} differs from the first chip's (slot {} vs "
                        "{})",
                        dev->id(),
                        bn.first,
                        bn.second,
                        st.slot,
                        s0.slot);
                }
            }
            first_chip = false;
        }
    }
    log_info(
        tt::LogOp,
        "flat svc ({}): {} DRISC service clients a chip on {} chips, {} cores a chip on device seats",
        key,
        C,
        mesh_device.get_devices().size(),
        down_cores.size());
    ds::at_mesh_close(mesh_device, [mesh = &mesh_device, key] { svc_held().erase({mesh, key}); });
    held = h;
    return h;
}

uint32_t drisc_env(const char* name, uint32_t dflt) {
    const char* e = std::getenv(name);
    return e && e[0] ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : dflt;
}
}  // namespace
#include "ttnn/operations/experimental/moe_block/common/chip_program.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"

#include <algorithm>
#include <cstdlib>
#include <array>
#include <cmath>
#include <map>
#include <string>

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <unordered_map>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace factory_detail {
using tt::tt_metal::CoreCoord;
// The flat expert's compile-time options by name (kernels/flat_options.hpp): every kernel of the program gets all of
// them as named compile-time args; a kernel's own values (its CBs, its semaphores) are added on top
using Options = std::map<std::string, uint32_t>;
using tt::constants::TILE_HEIGHT;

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
        {"rows_per_sub_block", p.row_tiles_per_sub_block * TILE_HEIGHT},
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
    // Row passes: when DST cannot hold a whole sub-block's gate/up tiles, the gate/up compute does a sub-block in
    // passes of RP row tiles each (4 DST tiles' worth, at most the sub-block's MT); RP 0: one pass.
    const bool gu_rp = p.gate_up_row_passes && !p.gate_up_full_sync;
    const uint32_t RP = gu_rp ? std::min(MT, std::max(1u, kDstFp32HalfSyncTiles / p.gate_up_weight_tiles_per_row)) : 0;
    // The x path moves x in blocks of XR row tiles: a row pass's rows with row passes, else a sub-block's. Each pass
    // then waits for and frees its own x blocks, so the next sub-block's x streams in during the whole sub-block, not
    // only once the last pass frees the ring. The ring keeps its bytes: p.x_ring_blocks blocks of MT row tiles are
    // MT / XR times as many x blocks.
    const uint32_t XR = gu_rp ? RP : MT;
    TT_FATAL(MT % XR == 0, "flat_routed_expert: x rows {} do not divide the sub-block's {}", XR, MT);
    // (the x path counts an expert's x row groups - XR row tiles over all K blocks - in 16 bits: the x forwarder's
    // list, gate_up_core_reader.cpp)
    TT_FATAL(
        (uint64_t(p.max_tokens_per_expert) + XR * TILE_HEIGHT - 1) / (XR * TILE_HEIGHT) < (1u << 16),
        "flat_routed_expert: {} tokens an expert in x row groups of {} rows: over 65535 row groups",
        p.max_tokens_per_expert,
        XR * TILE_HEIGHT);
    const uint32_t x_blk = MT * kKBlk, x_ring_bytes = p.x_ring_blocks * x_blk * x_tile;
    const uint32_t x_bytes = XR * kKBlk * x_tile;  // an x block
    const uint32_t PIN = cfg.pin;
    TT_FATAL(NR == 2, "flat_routed_expert: two gate/up rectangles");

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
    // x delivery: x is read from DRAM once, by the helper relays (one per gate/up rectangle), and delivered by unicast
    // "snakes", not multicast (a relay's multicast into its rectangle wedged NOC0 beside the weight and DRAM traffic).
    // Each primary relay writes its blocks into its rectangle's snake head; every gate/up core then forwards each block
    // to the next core of the snake (down a column, wrapping inside the rectangle, one column over, on down) once that
    // core has freed the block's ring slot. A block travels as x_pieces pieces, each forwarded as soon as it has
    // arrived (cut-through: the next core need not wait for the whole block). The forwarder runs on the
    // gate/up NCRISC on NOC0 (gate_up_x_forwarder.cpp), the receiver on the BRISC on NOC1 (gate_up_core_reader.cpp).
    // (a piece is one NoC write into L1: its size a multiple of the L1 alignment)
    const uint32_t l1_align = tt::tt_metal::hal::get_l1_alignment();
    const auto aligned = [&](uint32_t n) { return x_bytes % n == 0 && (x_bytes / n) % l1_align == 0; };
    // Pieces a block: one a row tile when the x path is split by row pass (XR < MT: fewer, larger pieces than 4 a
    // block, so the pieces in flight carry more bytes: GLM-5.3 4x4 M 320 1055 vs 1192 us with 4 a 2-row block); else
    // kXPieces (set with the op), or 2 / 1 when 4 pieces would not be L1-aligned.
    constexpr uint32_t kXPieces = 4;
    const uint32_t x_pieces = XR < MT && aligned(XR) ? XR : (aligned(kXPieces) ? kXPieces : (aligned(2) ? 2 : 1));
    // Pieces the forwarder keeps in flight: X_FWD_DEPTH while it forwards a schedule entry (an expert, or a pinned
    // expert's share) of at least X_FWD_DEEP_ROW_TILES row tiles, X_FWD_SHALLOW for shorter entries (whose weight
    // reads, beside it on the NOC, it would slow). Measured against 3 everywhere on a P150: GLM-5.3 4x4 10240 uniform
    // 1218.3 -> 1157 us (-5.1%), DSV4.1-Flash 8x4 5120 hot -12.1%, K3 8x4 5120 hot -2.8%, no case +0.3% or more;
    // short experts (GLM-5.3 8x4 5120 uniform) stay at 3. The forwarder's transaction ids are 1 .. X_FWD_DEPTH; the
    // weight reads' on the same RISC start at 8.
    constexpr uint32_t X_FWD_DEPTH = 6, X_FWD_SHALLOW = 3, X_FWD_DEEP_ROW_TILES = 6;
    // (8: kGateUpReadFirstTrid, kernels/gate_up_weight_read.hpp - a kernel header; the forwarder asserts it too)
    static_assert(X_FWD_DEPTH < 8, "the x forwarder's transaction ids 1 .. X_FWD_DEPTH stay below the weight reads'");
    log_info(
        tt::LogOp,
        "flat_routed_expert: x read once (helpers), unicast snakes: {} pieces a block, {} in flight for schedule "
        "entries of {}+ row tiles, else {}",
        x_pieces,
        X_FWD_DEPTH,
        X_FWD_DEEP_ROW_TILES,
        X_FWD_SHALLOW);
    struct XLink {
        uint32_t pred = 0, succ0 = 0;
    };
    std::vector<XLink> xlink(ngu);
    std::vector<uint32_t> x_head(NR, 0);  // each rectangle's snake head (gate/up index)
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
                const uint32_t y = y0 + (row - y0 + r) % H;
                seq.push_back(at.at({x0 + i, y}));
                if (r + 1 == H) {
                    row = y;  // the next column starts on this row
                }
            }
        }
        x_head[k] = seq.front();
        for (size_t j = 0; j < seq.size(); ++j) {
            XLink& l = xlink[seq[j]];
            l.pred = j ? pk(p.gate_up_cores[seq[j - 1]]) : 0;
            l.succ0 = j + 1 < seq.size() ? pk(p.gate_up_cores[seq[j + 1]]) : 0;
        }
    }
    const uint32_t ng_bytes = 4 * p.global_experts;
    // (the schedule args, expert_schedule.hpp: every expert with tokens is served - from 1 token, no upper bound)
    constexpr uint32_t kServeFromTokens = 1, kServeUpToTokens = 1000000000;
    Args dyn;
    dyn.a(FlatAddr::Counts)
        .a(FlatAddr::Regions)
        .lit(ng_bytes)
        .lit(kServeFromTokens)
        .lit(kServeUpToTokens)
        .a(FlatAddr::Ids)
        .lit(4 * E);

    // ---- compile-time options (kernels/flat_options.hpp) ----
    // (the schedule page and one scratch buffer: the plan's sizes, flat_routed_expert_plan.hpp)
    const uint32_t meta_bytes = flat_schedule_page_bytes(E);
    const uint32_t dyn_half = flat_schedule_scratch_bytes(p.global_experts, E);
    const uint32_t nreg_gu = p.gate_up_weight_ring_blocks / p.gate_up_k_blocks;
    bool dn_reg = PIN != 0;
    for (uint32_t d = 0; d < ND && dn_reg; ++d) {
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(p.down_columns_per_core[d], It);
        const uint32_t k_blocks = It / kd;  // (kd divides It)
        dn_reg = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * k_blocks)) == nreg_gu * k_blocks;
    }
    // gate/up row passes: DST holds fewer row tiles of gate/up tiles than a sub-block has (4 fp32 tiles, half sync)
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
    // x (the primaries' writes into the snake heads, the snake's forwarding) gets unicast VC 3 to itself, so it does
    // not queue behind other traffic: h is on VC 0, the weight read requests and the default writes on 1, row-major y
    // on 2 (the combine uses none of them).
    options["x_vc"] = 3;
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
    // Gate/up weight reads in flight a core: 1 at 16+ experts a chip with whole-tile gate / up - a bank's cores then
    // share it evenly (at 2, some cores of a bank got far more of it than others: GLM-5.3 4x4, 80 / 160 / 240 tokens
    // an expert -3 to -5%) - else 2 (fewer experts a chip and the half-width units need the second read in flight: 1
    // slowed them up to +7%).
    constexpr uint32_t kOneReadMinExperts = 16;
    const uint32_t gu_rif =
        E >= kOneReadMinExperts && !p.half_width_gate_up ? 1 : FlatRoutedExpertPlan::gate_up_reads_in_flight;
    options["gate_up_reads_in_flight"] = gu_rif;
    options["gate_up_read_pieces"] = p.gate_up_block_pieces;
    // svc_down (FLAT_FEATURES): the down weights through the DRISC service, the down NCRISC issuing its own copies
    // (down_weight_reader svc mode: a command per FLAT_SVC_CHUNK blocks of a load, up to 8 queued; published as each
    // completes); every down core reads one bank (the plan's bank patterns)
    const bool svc_down = flat_features::on("svc_down");
    options["down_svc"] = svc_down ? 1u : 0u;
    if (svc_down) {
        log_info(tt::LogOp, "flat_routed_expert: features [svc_down]");
    }
    options["preload_loads"] = cfg.layout.preload_loads;
    options["preload_only"] = cfg.layout.preload_only ? 1u : 0u;
    // a preload's skipped cores (kernels/flat_preload_here.hpp): up to 16, (x << 8) | y logical, unused 0xFFFFFFFF;
    // they read their first preload loads themselves, FLAT_PRELOAD_SKIP_DEPTH (1 .. 8, default 8) pieces in flight
    TT_FATAL(
        cfg.layout.preload_skip.size() <= 16,
        "flat_routed_expert: {} preload_skip cores (16 at most)",
        cfg.layout.preload_skip.size());
    options["preload_skip_n"] = static_cast<uint32_t>(cfg.layout.preload_skip.size());
    for (uint32_t i = 0; i < 16; ++i) {
        options["preload_skip_" + std::to_string(i)] =
            i < cfg.layout.preload_skip.size() ? cfg.layout.preload_skip[i] : 0xFFFFFFFFu;
    }
    {
        const char* e = std::getenv("FLAT_PRELOAD_SKIP_DEPTH");
        const uint32_t d = e && *e ? static_cast<uint32_t>(std::atoi(e)) : 8u;
        options["preload_skip_depth"] = std::clamp(d, 1u, 8u);
    }
    options["gate_up_mailbox_sem"] = 0;
    options["gate_up_grant_sem"] = GRANT;
    options["gate_up_data_sem"] = DATA;
    // Start-up cap: until a gate/up core has its first x row group (all K blocks of the first x_row_tiles rows), it
    // lets its weight reads fill only 8 landing slots of its ring, not the whole ring (two experts' gate/up weights).
    // All 64 cores filling their rings at launch slows the start of the x snake, and the snake's tail paces every core
    // (through the h buffers). Only for loads of 24+ blocks: shorter ones need the full prefetch. 0: no cap. (The
    // reader lifts it early when its x ring holds fewer than K blocks: gate_up_core_reader.cpp.) On a P150, against no
    // cap: GLM-5.3 4x4 10240 -1.4%, 8x4 10240 -1.6%, K2.7 -1.2%; GLM-5.3-Flash's 16-block loads +1.8% at 8.
    constexpr uint32_t kStartCapMinBlocks = 24, kStartCapSlots = 8;
    options["gate_up_w_start"] = p.gate_up_k_blocks >= kStartCapMinBlocks ? kStartCapSlots : 0u;
    // the h exchange: the gate/up cores' slices into the down chain heads' buffers (one gather semaphore a buffer), go
    options["gate_up_core_count"] = ngu;
    options["gate_up_tile_pairs"] = NP;
    options["h_buffers"] = p.down_h_buffers;
    options["h_gather_sem_0"] = GATH;
    options["h_gather_sem_1"] = GATH1;
    options["h_gather_sem_2"] = GATH2;
    options["go_sem"] = GO;
    options["half_width_gate_up"] = p.half_width_gate_up ? 1 : 0;
    options["gate_up_units"] = p.units_per_core;
    options["gate_up_units_h_tiles"] = p.units_per_core ? p.h_tiles_per_core : 0;
    options["row_tiles_per_pass"] = RP;
    options["x_ring_xblocks"] = p.x_ring_blocks * (MT / XR);  // (the plan's ring in x blocks of XR row tiles)
    options["x_row_tiles"] = XR;
    options["y_row_major"] = cfg.y_row_major ? 1 : 0;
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
        kernel_descriptor.config =
            ComputeConfigDescriptor{.math_fidelity = fidelity, .fp32_dest_acc_en = fp32, .dst_full_sync_en = full_sync};
        return add_kernel(program, std::move(kernel_descriptor));
    };

    // row-major y (cfg.y_row_major): the down compute pack-untilizes, the writers send row segments (y_row_major.hpp)
    const bool yrm = cfg.y_row_major;
    // the row-major out CB (bf16 row tiles of PCD pages) takes what the down cores' arena holds after the out region's
    // start up to the CBs every arena core shares (meta 6 / counts 7 at meta_off, past the largest role; the plan's
    // margin kDownOutMarginBytes is kept), at most 2 MT (a virtual expert ahead: kYRowsAheadSubBlocks) and 8 (the
    // writers' transaction ids 8..15: kYRowsMax)
    constexpr uint32_t kYRowsAheadSubBlocks = 2, kYRowsMax = 8;
    auto yrm_rows = [&](uint32_t pw) {
        const uint32_t room = p.schedule_page_offset - p.down_output_offset - kDownOutMarginBytes;
        return std::min({room / (pw * kBf16TileBytes), kYRowsAheadSubBlocks * MT, kYRowsMax});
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
        const uint32_t x_page_bytes = t.x.logical_shape()[-1] * kBf16Bytes, seg_bytes = p.row_segment_bytes;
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
             {"x_page_bytes", x_page_bytes},
             {"row_chunks_per_read_barrier", XRD_BATCH},
             {"token_index_arg", idx_arg},
             {"x_pages_per_row", p.hidden / t.x.logical_shape()[-1]}});
        // (the helpers read / tilize all of x; the primaries only multicast it)
        const auto k_x_reader =
            dm("x_injector_reader.cpp", x_helper_cores, DataMovementProcessor::RISCV_0, NOC::NOC_1, x_reader_options);
        cp("x_injector_tilize_compute.cpp",
           x_helper_cores,
           with_added(options, {{"x_row_major_cb", X_ROW_MAJOR_CB}, {"x_super_block_cb", X_SUPER_BLOCK_CB}}));
        // one kernel per primary, its credits to the helpers on its own semaphore (5 / 6 there)
        std::vector<KernelHandle> k_x_injectors;
        k_x_injectors.reserve(NR);
        for (uint32_t q = 0; q < NR; ++q) {
            k_x_injectors.push_back(
                dm("x_injector_writer.cpp",
                   {p.relay_cores[q]},
                   DataMovementProcessor::RISCV_1,
                   NOC::NOC_0,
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
                   NOC::NOC_0,
                   with_added(
                       options,
                       {{"x_super_block_cb", X_SUPER_BLOCK_CB},
                        {"x_landing_slots", p.relay_landing_slots},
                        {"x_primary_data_sem", k ? 7u : 4u},
                        {"x_helper_credit_sem", 5}})));
        }
        // (a super-block as the x path ships it: XR row tiles. On the primary, helper k's landing ring starts after k
        // rings of relay_landing_slots such super-blocks - x_injector_writer.cpp)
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
                xm.a(FlatAddr::Arena, p.x_ring_offset)
                    .lit(pk(p.gate_up_cores[x_head[k]]))
                    .a(FlatAddr::Words)
                    .lit(pk(p.relay_cores[NR]))
                    .a(FlatAddr::Arena, p.relay_landing_offset)
                    .lit(p.relay_landing_slots)
                    .lit(pk(p.relay_cores[NR + 1]));
                xm.cat(dyn);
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
            x_bytes % x_pieces == 0 && (x_bytes / x_pieces) % l1_align == 0,
            "flat_routed_expert: x pieces {} of a {} B x block must be {} B aligned",
            x_pieces,
            x_bytes,
            l1_align);
        const KernelHandle kr = dm(
            "gate_up_core_reader.cpp", p.gate_up_cores, DataMovementProcessor::RISCV_0, NOC::NOC_1, gu_reader_options);
        const KernelHandle k_x_forwarder =
            dm("gate_up_x_forwarder.cpp",
               p.gate_up_cores,
               DataMovementProcessor::RISCV_1,
               NOC::NOC_0,
               with_added(
                   options,
                   {{"x_forward_depth", X_FWD_DEPTH},
                    {"x_forward_depth_shallow", X_FWD_SHALLOW},
                    {"x_forward_deep_row_tiles", X_FWD_DEEP_ROW_TILES}}));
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
                const uint32_t cg_ = r * p.column_groups_per_weight_slot + j;  // (the core's column group)
                Args a;
                // the grant counter's semaphore id, column group, chain heads, GATH, h_all, head xy
                a.lit(GRANT).lit(cg_).lit(head_xy.size()).lit(GATH).a(FlatAddr::Arena, p.down_h_offset).cat(dyn);
                // the gate/up weight reads (gate_up_weight_read.hpp, on this core's NCRISC): weights, bank, this core's
                // first block (block j of its slot's region, which is the whole of bank r's), chunk bytes, landing ring
                // (the arena's start)
                Args gw;
                gw.a(FlatAddr::GateUp)
                    .lit(r)
                    .lit(j * p.weight_block_tiles * w_tile)
                    .lit(p.column_groups_per_weight_slot * p.weight_block_tiles * w_tile)
                    .a(FlatAddr::Arena, 0);
                add_rt(kr, gc, a);
                // x ring, predecessor (+ its free word's sem), successor, relay + this core's word there
                Args f;
                f.a(FlatAddr::Arena, p.x_ring_offset)
                    .lit(xlink[ci].pred)
                    .lit(SFREE)
                    .lit(xlink[ci].succ0)
                    .lit(pk(p.relay_cores[p.rectangle_of(gc)]))
                    .a(FlatAddr::Words, 0);
                f.cat(gw);
                add_rt(k_x_forwarder, gc, f);
                set_runtime_args(program.kernels[kc], gc, std::vector<uint32_t>{(cg_ * p.units_per_core) & 1u});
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
        const bool y_nc = yrm;
        TT_FATAL(
            !cfg.cmb_rt || y_nc, "flat_routed_expert: a combine overlap writes y from the down NCRISC (row-major)");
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
        const auto kr =
            dm("down_core_writer.cpp",
               cores,
               DataMovementProcessor::RISCV_0,
               NOC::NOC_1,
               with_added(
                   down_options,
                   {{"h_all_cb", 2},
                    {"h_all_tiles", p.down_h_buffer_tiles},
                    {"h_pieces", H_PIECES},
                    {"out_cb", 16},
                    {"out_tiles", out}}));
        // (svc_down: the svc args' index - after the reader's own (3 + schedule), the row-major y args (2) and, with a
        // combine overlap, the writer index, report and L1 hand-off args)
        const uint32_t svc_at = !y_nc         ? 3 + static_cast<uint32_t>(dyn.v.size())
                                : !cfg.cmb_rt ? w_widx
                                              : w_widx + 1 + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0);
        const auto kw =
            dm("down_weight_reader.cpp",
               cores,
               DataMovementProcessor::RISCV_1,
               NOC::NOC_0,
               with_added(
                   writer_options(down_options, w_widx),
                   {{"down_weight_cb", 1},
                    {"weight_tile_bytes", w_tile},
                    {"down_weight_reads_per_barrier", DW_BATCH},
                    {"down_svc_args_at", svc_at}}));
        program.kernels[kr].common_runtime_args = gu_xy;  // (the gate/up cores' xy: the same on every down core)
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
            add_rt(kr, dc, a);
            Args w;
            w.a(FlatAddr::Down)
                .lit(p.down_bank_pattern[d])
                .lit(p.down_weight_region_base[d] * p.down_weight_region_bytes)
                .cat(dyn);
            if (y_nc) {
                w.a(FlatAddr::Y).lit(p.down_first_columns[d]);
            }
            Args wfull = y_nc ? add_writer_rt(kw, dc, w, w_widx) : w;
            if (svc_down) {  // (down_weight_reader svc mode: its device seat, its page, its own xy, the chunk - at
                             //  down_svc_args_at, after the y writer's and the combine hand-off's args)
                TT_FATAL(wfull.v.size() == svc_at, "flat svc_down: the args end at {}, not {}", wfull.v.size(), svc_at);
                const uint32_t banks = p.dram_banks;
                const uint32_t n_down = static_cast<uint32_t>(p.down_cores.size());
                std::vector<uint32_t> dbank(n_down);
                for (uint32_t dd = 0; dd < n_down; ++dd) {
                    const uint32_t pat = p.down_bank_pattern[dd];
                    for (uint32_t j = 1; j < banks; ++j) {
                        TT_FATAL(
                            ((pat >> (4 * j)) & 0xF) == (pat & 0xF),
                            "flat_routed_expert svc_down: down core {} reads several banks",
                            dd);
                    }
                    dbank[dd] = pat & 0xF;
                }
                const auto svc = svc_seats_for(mesh_device, "down", p.down_cores, dbank, banks);
                const auto& st = svc->seat[d];
                wfull.lits(
                    {st.drisc_x,
                     st.drisc_y,
                     st.command_queue_addr,
                     st.doorbell_addr,
                     svc->page_addr[d],
                     st.bank_noc_xy_addr,
                     // (the service's packing: (y << 6) | x, TRANSLATED - not pk's x << 16 | y)
                     static_cast<uint32_t>((phys(dc).y << 6) | phys(dc).x),
                     drisc_env("FLAT_SVC_CHUNK", 8u)});
            }
            add_rt(kw, dc, wfull);
            set_runtime_args(program.kernels[kc], dc, std::vector<uint32_t>{0});
        }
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
            arena_cb(16, p.down_output_offset, bytes, cores, bfp8, kBfp8TileBytes);
            return;
        }
        TT_FATAL(yrm_rows(pw) >= 1, "flat_routed_expert: row-major y: no room for one row tile");
        arena_cb(
            16,
            p.down_output_offset,
            yrm_rows(pw) * pw * kBf16TileBytes,
            cores,
            tt::DataFormat::Float16_b,
            kBf16TileBytes);
    };
    // (the read / tilize CBs on the helper relays only: the primaries read nothing - their arena there is free)
    const std::vector<CoreCoord> helper_relays(p.relay_cores.begin() + NR, p.relay_cores.end());
    arena_cb(
        0,
        0,
        kRmChunks * TILE_HEIGHT * p.row_segment_bytes,
        helper_relays,
        tt::DataFormat::Float16_b,
        p.row_segment_bytes);
    arena_cb(1, p.super_block_offset, kSbSlots * MT * p.super_block_tiles * x_tile, helper_relays, xf, x_tile);
    arena_cb(1, 0, p.gate_up_weight_ring_blocks * p.weight_block_tiles * w_tile, p.gate_up_cores, wf, w_tile);
    arena_cb(0, p.x_ring_offset, x_ring_bytes, p.gate_up_cores, xf, x_tile);
    arena_cb(3, p.h_local_offset, p.down_h_buffers * MT * p.h_tiles_per_core * h_tile, p.gate_up_cores, hf, h_tile);
    arena_cb(16, p.pack_cb_offset, kBf16TileBytes, p.gate_up_cores, tt::DataFormat::Float16_b, kBf16TileBytes);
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
        out_cb(cores, pw, 2 * MT * pw * kBfp8TileBytes);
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
    // (L1 hand-off arg 4: the writers taking turns on the row trailers - every y writer; y_row_major.hpp
    // kArgTrailerWriters)
    constexpr uint32_t kTrailerWritersArg = 4;
    TT_FATAL(
        report.l1_args.empty() || report.l1_args.size() > kTrailerWritersArg,
        "flat_routed_expert: {} L1 hand-off args, no trailer writer count",
        report.l1_args.size());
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
            // (>=: svc_down's args follow the block - down_svc_args_at)
            a.size() >= handles.y_report_arg + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0),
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
            a[r + kFlatReportArgs + kTrailerWritersArg] = static_cast<uint32_t>(handles.y_writers.size());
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
        const auto handles =
            add_flat_routed_expert_program(desc, mesh_device, cfg, *flat_routed_expert_plan(mesh_device, cfg), t);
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
