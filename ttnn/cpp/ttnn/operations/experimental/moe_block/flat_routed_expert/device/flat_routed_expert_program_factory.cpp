// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <set>
#include <tracy/Tracy.hpp>
#include "flat_routed_expert_program_factory.hpp"

#include "flat_routed_expert_plan.hpp"
#include "ttnn/operations/experimental/moe_block/common/chip_program.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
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
using Defines = std::map<std::string, std::string>;

constexpr uint32_t XRD_BATCH = 2, DW_BATCH = 2;
// semaphore ids (16 created in order on every role core)
[[maybe_unused]] constexpr uint32_t DATA = 4, HARR = 5, GO = 6, DONE = 7, GATH = 8, XARR = 9, SFREE = 10, HFREE = 11,
                                    HSFREE = 12, GATH1 = 14, GATH2 = 15;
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

std::vector<std::pair<std::string, std::string>> flat_schedule_defines(
    const FlatRoutedExpertConfig& cfg, const FlatRoutedExpertPlan& p) {
    const uint32_t se_max_e = p.E <= 16 ? 16 : (p.E <= 32 ? 32 : 64);
    std::vector<std::pair<std::string, std::string>> d{
        {"SE_RPS", std::to_string(p.mt * 32)},
        {"SE_MAX_E", std::to_string(se_max_e)},
        {"SE_GU_NREG", std::to_string(p.ring_g / p.nk_gu)}};
    if (p.mt_d != 0 && p.mt_d < p.mt) {
        // LAB (FLAT_LAB_MTD): the roles count sub-blocks in different sizes; every role orders the experts by the
        // down side's (finest) count so the gate/up and down schedules list the experts alike
        d.emplace_back("SE_SORT_RPS", std::to_string(p.mt_d * 32));
    }
    if (cfg.pin) {
        d.emplace_back("SE_PIN_MIN", std::to_string(cfg.pin));
        // pin only a dominant expert (se_dyn_pin): at least 8 x the others' mean
        d.emplace_back("SE_PIN_RATIO", "8");
    }
    return d;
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
    const uint32_t E = p.E, MT = p.mt, NP = p.np, S = p.s, V = p.v, It = p.It, Ht = p.Ht;
    const uint32_t w_tile = p.w_tile, banks = p.banks, NR = p.rects.size();
    const uint32_t n_rd = p.readers.size(), ngu = p.gu.size(), ND = p.down.size();
    // x after the tilize and h after gate/up: bfp8 tiles, or bf16 with layout.x_bf16 / h_bf16 (the plan's sizes)
    const uint32_t x_tile = p.x_tile, h_tile = p.h_tile;
    const uint32_t x_blk = MT * kKBlk, x_bytes = x_blk * x_tile;
    const uint32_t PIN = cfg.pin;
    TT_FATAL(NR == 2, "flat_routed_expert: two gate/up rectangles");

    // ---- per-core pieces ----
    std::vector<uint32_t> head_xy, gu_xy;
    const uint32_t coord_xy = pk(p.coords[0]);
    for (uint32_t d : p.d_heads) {
        head_xy.push_back(pk(p.down[d]));
    }
    for (uint32_t i = 0; i < ngu; ++i) {
        gu_xy.push_back(pk(p.gu[i]));
    }
    std::vector<std::vector<uint32_t>> rect_cores(NR);
    for (uint32_t ci = 0; ci < ngu; ++ci) {
        rect_cores[p.rect_of(p.gu[ci])].push_back(ci);
    }
    // x delivery: x read once by the helpers (the plan's two full rectangles, one helper each) and unicast snakes, no
    // multicast: the NOC0 wedge of a relay's multicast into the gate/up rectangle beside the weight and DRAM
    // traffic. Each primary unicasts its blocks into its rectangle's snake head; the gate/up cores forward them
    // along the snake (down a column, wrapping inside the rectangle, one column over, on down), each piece once its
    // successor has freed the block's slot. One snake a rectangle (2: the relay writes every block twice - GLM-5.3 M
    // 1024 238.7 vs 205.5 us / expert, multicast 211.5), 4 cut-through pieces, the forwarder on the gate/up NCRISC
    // (gate_up_x_forwarder.cpp) on NOC0 with 3 pieces in flight, the receiver (gate_up_core_reader.cpp, BRISC) on NOC1.
    const auto aligned = [&](uint32_t n) { return x_bytes % n == 0 && (x_bytes / n) % 16 == 0; };
    const uint32_t x_pieces = aligned(4) ? 4 : (aligned(2) ? 2 : 1);
    uint32_t X_FWD_DEPTH = 3;
    if (const char* e = std::getenv("FLAT_LAB_XDEPTH"); e != nullptr && *e) {  // LAB: x pieces in flight a hop
        X_FWD_DEPTH = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
    }
    log_info(
        tt::LogOp,
        "flat_routed_expert: x read once (helpers), unicast snakes (snakes 1 pieces {} NCRISC forwarder NOC0 depth {})",
        x_pieces,
        X_FWD_DEPTH);
    struct XLink {
        uint32_t pred = 0, succ0 = 0;
    };
    std::vector<XLink> xlink(ngu);
    std::vector<uint32_t> x_head(NR, 0);  // each rectangle's snake head (gate/up index)
    for (uint32_t k = 0; k < NR; ++k) {
        const auto [x0, x1, y0, y1] = p.rects[k];
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> at;
        for (uint32_t ci : rect_cores[k]) {
            at[{p.gu[ci].x, p.gu[ci].y}] = ci;
        }
        const uint32_t W = x1 - x0 + 1, H = y1 - y0 + 1;
        TT_FATAL(at.size() == W * H, "flat x snakes: rectangle {} is not full of gate/up cores", k);
        // the snake: from the relay's row, down a column (wrapping inside the rectangle, one NoC hop a step, NOC0:
        // east / south), one column over, on down from that row - every core forwards once
        const uint32_t yr = std::clamp<uint32_t>(p.relays[k].y, y0, y1);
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
            l.pred = j ? pk(p.gu[seq[j - 1]]) : 0;
            l.succ0 = j + 1 < seq.size() ? pk(p.gu[seq[j + 1]]) : 0;
        }
    }
    const uint32_t ng_bytes = 4 * p.NG;
    Args dyn;
    dyn.a(FlatAddr::Counts).a(FlatAddr::Regions).lit(ng_bytes).lit(1).lit(1000000000).a(FlatAddr::Ids).lit(4 * E);

    // ---- defines ----
    const uint32_t se_max_e = E <= 16 ? 16 : (E <= 32 ? 32 : 64);
    const uint32_t meta_bytes = se_max_e == 16 ? 512 : (se_max_e == 32 ? 1024 : 2048);
    const uint32_t dyn_need = (ng_bytes + 63) / 64 * 64 + (4 * E + 63) / 64 * 64;
    uint32_t dyn_half = 512;
    while (dyn_half < dyn_need) {
        dyn_half *= 2;
    }
    const uint32_t nreg_gu = p.ring_g / p.nk_gu;
    bool dn_reg = PIN != 0;
    for (uint32_t d = 0; d < ND && dn_reg; ++d) {
        const uint32_t kd = FlatRoutedExpertPlan::kd_of(p.pcds[d], It);
        dn_reg = static_cast<uint32_t>(std::nearbyint(p.dring * (It / kd))) == nreg_gu * (It / kd);
    }
    Defines dyn_def = {{"SE_DYN_HALF", std::to_string(dyn_half)}, {"SE_META_BYTES", std::to_string(meta_bytes)}};
    for (const auto& [k, v] : flat_schedule_defines(cfg, p)) {  // (SE_RPS, SE_MAX_E, SE_GU_NREG, pinning)
        dyn_def[k] = v;
    }
    // The schedule's inputs (counts, regions, expert ids: one DRAM page each, all in bank 0) are read by every kernel
    // that builds the schedule (se_dyn_load), in the plain op as inside a combine overlap.
    if (dn_reg) {
        dyn_def["SE_DN_REG"] = "1";
    }
    // LAB (FLAT_LAB_MTD): the down kernels' schedule in down sub-blocks of mt_d row tiles
    Defines dyn_def_d = dyn_def;
    dyn_def_d["SE_RPS"] = std::to_string(p.mt_d * 32);
    const uint32_t MTD = p.mt_d, SD = p.s_d, VD = p.v_d;
    const bool hsplit = p.mt_d < p.mt;
    // h pieces per sub-block down the chains
    constexpr uint32_t H_PIECES = 32;
    auto with = [](Defines base, std::initializer_list<std::pair<const std::string, std::string>> extra) {
        for (const auto& kv : extra) {
            base[kv.first] = kv.second;
        }
        return base;
    };
    const std::string sbt = std::to_string(p.sbt);

    // ---- kernels + runtime args ----
    // combine overlap (cfg.cmb_rt): a writer's own args end with its writer index (SE_CMB_WIDX), then its report block
    // (SE_CMB_DONE_RT: kFlatReportArgs; SE_Y_L1: the kFlatYL1Args L1 hand-off args) - per-core args, filled by
    // set_flat_combine_report: the destinations differ by chip, and one program for the mesh needs alike common args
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
    // (the writers' per-core arg indices: the report after the writer index, the L1 hand-off after the report)
    auto cmb_def_at = [&](uint32_t widx_arg) {
        Defines d;
        if (cfg.cmb_rt) {
            d["SE_CMB_DONE_RT"] = std::to_string(widx_arg + 1);
            if (cfg.y_l1) {  // (flat_with_program: y rows straight into the combine's L1)
                d["SE_Y_L1"] = std::to_string(widx_arg + 1 + kFlatReportArgs);
            }
        }
        return d;
    };
    auto add_rt = [&](KernelHandle k, const CoreCoord& c, const Args& args) {
        set_runtime_args(program.kernels[k], c, args.v);
        for (const auto& [i, s, off] : args.addr) {
            sv.patches.push_back({k, c, i, s, off});
        }
    };
    // Every data-movement kernel's compile-time args end with the op's DRAM tensors' accessor args, from SE_ACC_CT on,
    // in flat_accessors.hpp's order: x, y, counts, regions, expert ids, token index, the combine's y-row tables (the
    // last two interleaved DRAM placeholders when this program has none).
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
                  std::vector<uint32_t> ct,
                  Defines defs) {
        defs["SE_ACC_CT"] = std::to_string(ct.size());
        ct.insert(ct.end(), acc_ct.begin(), acc_ct.end());
        KernelDescriptor kernel_descriptor;
        kernel_descriptor.kernel_source = std::string(KDIR) + name;
        kernel_descriptor.source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel_descriptor.core_ranges = rect_ranges(cores);
        kernel_descriptor.compile_time_args = std::move(ct);
        kernel_descriptor.defines = KernelDescriptor::Defines(defs.begin(), defs.end());  // (sorted by name)
        kernel_descriptor.opt_level = KernelBuildOptLevel::O2;  // (DataMovementConfig's default)
        kernel_descriptor.config =
            DataMovementConfigDescriptor{.processor = proc, .noc = noc, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
        return add_kernel(program, std::move(kernel_descriptor));
    };
    const auto fidelity = static_cast<MathFidelity>(cfg.math_fidelity);
    auto cp = [&](const std::string& name,
                  const std::vector<CoreCoord>& cores,
                  const std::vector<uint32_t>& ct,
                  const Defines& defs,
                  bool fp32 = false,
                  bool full_sync = false) {
        KernelDescriptor kernel_descriptor;
        kernel_descriptor.kernel_source = std::string(KDIR) + name;
        kernel_descriptor.source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel_descriptor.core_ranges = rect_ranges(cores);
        kernel_descriptor.compile_time_args = ct;
        kernel_descriptor.defines = KernelDescriptor::Defines(defs.begin(), defs.end());  // (sorted by name)
        kernel_descriptor.opt_level = KernelBuildOptLevel::O3;                            // (ComputeConfig's default)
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
        const uint32_t room = (p.rn_dn ? p.rn_off : p.meta_off - 2048) - p.o_off;
        return std::min({room / (pw * 2048), 2 * MTD, 8u});
    };
    auto yrm_def = [&](Defines d, uint32_t pw = 0) {
        if (yrm) {
            d["SE_Y_RM"] = "1";
            if (pw) {
                d["SE_Y_RM_ROWS"] = std::to_string(yrm_rows(pw));
            }
        }
        return d;
    };
    // x relays: primaries (feed their snake) + helpers (read / tilize half of x each, into both primaries' rings)
    auto rl_off = [&](uint32_t idx) { return idx < NR ? 0 : (idx - NR) / NR + 1; };
    auto rl_sb = [&](uint32_t idx) {
        uint32_t n = 0;
        for (uint32_t g = 0; g < V * p.nsb; ++g) {
            n += g % p.vstride == rl_off(idx);
        }
        return n;
    };
    {
        // indexed mode: the token index address is the relay reader's last runtime arg (after dyn)
        const bool indexed = t.token_index.has_value();
        const uint32_t idx_arg = 3 + static_cast<uint32_t>(dyn.v.size());
        // the relay reads x in segments of sbt x 32 bf16 (one super-block row): a segment must not straddle two x
        // pages (they sit in different banks), so the page is a multiple of the segment or divides it
        const uint32_t x_page_bytes = t.x.logical_shape()[-1] * 2, seg_bytes = p.sbt * 64;
        TT_FATAL(
            x_page_bytes % seg_bytes == 0 || seg_bytes % x_page_bytes == 0,
            "flat_routed_expert: x page of {} B (hidden {} / x_pages_per_row {}) must be a multiple or a divisor of "
            "the {} B read segment",
            x_page_bytes,
            p.H,
            p.H / t.x.logical_shape()[-1],
            seg_bytes);
        Defines x_reader_def = with(dyn_def, {{"SE_SBT", sbt}});
        if (indexed) {
            x_reader_def["XRD_INDEXED"] = "1";
        }
        TT_FATAL(kRmChunks % XRD_BATCH == 0, "flat_routed_expert: XRD_BATCH must divide the row-major chunks");
        // x reads on NOC1, the relays' sends on NOC0 (one RISC per NoC on a relay: dedicated-NoC mode)
        const std::vector<CoreCoord> x_helper_cells(p.relays.begin() + NR, p.relays.end());
        const std::vector<uint32_t> x_reader_ct = {
            0, t.x.logical_shape()[-1] * 2, E, MT, p.nsb, S, XRD_BATCH, idx_arg, p.H / t.x.logical_shape()[-1]};
        // (the helpers read / tilize all of x; the primaries only multicast it)
        const auto k_x_reader =
            dm("x_injector_reader.cpp",
               x_helper_cells,
               DataMovementProcessor::RISCV_0,
               NOC::NOC_1,
               x_reader_ct,
               x_reader_def);
        cp("x_injector_tilize_compute.cpp", x_helper_cells, {0, 1, MT}, with(dyn_def, {{"SE_SBT", sbt}}));
        const Defines x_injector_def = with(dyn_def, {{"SE_SBT", sbt}, {"XMC_CHAIN_PIECES", std::to_string(x_pieces)}});
        // one kernel per primary, its credits to the helpers on its own semaphore (5 / 6 there)
        std::vector<KernelHandle> k_x_injectors;
        for (uint32_t q = 0; q < NR; ++q) {
            k_x_injectors.push_back(
                dm("x_injector_writer.cpp",
                   {p.relays[q]},
                   DataMovementProcessor::RISCV_1,
                   NOC::NOC_0,
                   {1, MT, x_tile, p.x_slots, XARR, kKBlk, E, p.nsb},
                   with(x_injector_def, {{"XMC_CREDIT_SEM", std::to_string(5 + q)}})));
        }
        // one kernel per helper k: its arrivals are semaphore {4, 7}[k] on both primaries, its credits come back on 5
        // (primary 0) and 6 (primary 1)
        std::vector<KernelHandle> k_x_helpers;
        for (uint32_t k = 0; k < NR; ++k) {
            k_x_helpers.push_back(
                dm("x_injector_helper_writer.cpp",
                   {p.relays[NR + k]},
                   DataMovementProcessor::RISCV_1,
                   NOC::NOC_0,
                   {1, MT, x_tile, p.land_slots, k ? 7u : 4u, 5, E, p.nsb},
                   with(dyn_def, {{"SE_SBT", sbt}})));
        }
        const uint32_t sbb = MT * p.sbt * x_tile;
        for (uint32_t idx = 0; idx < p.relays.size(); ++idx) {
            const CoreCoord rl = p.relays[idx];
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
                xm.a(FlatAddr::Arena, p.x_off)
                    .lit(pk(p.gu[x_head[k]]))
                    .a(FlatAddr::Words)
                    .lit(pk(p.relays[NR]))
                    .a(FlatAddr::Arena, p.land_off)
                    .lit(p.land_slots)
                    .lit(pk(p.relays[NR + 1]));
                xm.cat(dyn);
                add_rt(k_x_injectors[idx], rl, xm);
            } else {
                Args hl;
                hl.lit(pk(p.relays[0]))  // (primary 0 first, ring k on both primaries)
                    .a(FlatAddr::Arena, p.land_off + k * p.land_slots * sbb)
                    .lit(rl_sb(idx))
                    .lit(1)
                    .lit(0)
                    .cat(dyn);
                hl.lit(NR).lit(k);        // (x_injector_helper_writer.cpp SE_X2: every NR-th super-block from k)
                hl.lit(pk(p.relays[1]));  // (the second primary)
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
        // locally; the x forwarder (NCRISC) on NOC0 reads their consumed count / end marker in semaphores 2 / 3 (free
        // on gate/up cores), one successor, X_FWD_DEPTH pieces in flight
        Defines gu_reader_def = with(dyn_def, {{"SE_X_FWD_NC_CONS", "2"}, {"SE_X_FWD_NC_END", "3"}});
        // gate/up weights read by the gate/up cores (gate_up_weight_read.hpp): the receiver's grant counter (GRANT) and
        // its landed-blocks count (DATA), semaphore 0 the loads-list mailbox to the NCRISC reader
        const Defines gu_def = {
            {"SE_GU_BLK", std::to_string(p.slot * w_tile)},
            {"SE_GU_PER_E", std::to_string(p.nk_gu)},
            {"SE_GU_DEPTH", std::to_string(p.gu_depth)},
            {"SE_GU_PIECES", std::to_string(p.gu_pieces)},
            {"SE_GU_MBOX_SEM", "0"},
            {"SE_GU_GRANT_SEM", std::to_string(GRANT)},
            {"SE_GU_DATA_SEM", std::to_string(DATA)},
            {"SE_DYN_HALF", dyn_def.at("SE_DYN_HALF")}};
        gu_reader_def.insert(gu_def.begin(), gu_def.end());
        if (hsplit) {  // LAB: each gate/up sub-block sent as mt / mt_d down sub-blocks
            gu_reader_def["SE_HSPLIT"] = std::to_string(p.mt_d);
        }
        if (p.nu) {  // 16-column units: the h run from K-tile cg NU / 2, half tiles at the ends
            gu_reader_def["SE_HG_NU"] = std::to_string(p.nu);
            gu_reader_def["SE_HPC"] = std::to_string(p.hpc);
        }
        const std::vector<uint32_t> gu_reader_ct = {0,         x_blk,  1,     p.slot, p.nk_gu,  p.ring_g, 3,
                                                    MT,        h_tile, ngu,   DATA,   GO,       p.hbuf,   XARR,
                                                    p.x_slots, NP,     GATH1, GATH2,  x_pieces, E};
        TT_FATAL(
            x_bytes % x_pieces == 0 && (x_bytes / x_pieces) % 16 == 0,
            "flat_routed_expert: x pieces {} of a {} B x block must be 16 B aligned",
            x_pieces,
            x_bytes);
        const bool gu_rp = p.gu_rp && !p.gu_full_sync;
        Defines cdef = with(dyn_def, {{"SE_DST_TILES", std::to_string(gu_rp ? 4 : p.dst_tiles)}});
        // (the activation: its kind the named compile-time arg, its constants the defaults the code stands for -
        // common/kernels/expert_activation.hpp, routed_activation_code)
        for (const auto& [name, value] : expert_activation_defines(default_expert_activation(cfg.activation))) {
            cdef[name] = value;
        }
        if (gu_rp) {
            cdef["SE_GU_RP"] = std::to_string(std::max(1u, 4 / p.gwt));
            cdef["SE_XSLOTS"] = std::to_string(p.x_slots);
        }
        TT_FATAL(
            !p.hg || cfg.activation <= 3,
            "flat_routed_expert: half-width gate / up tiles take SiLU / SwiGLU-OAI / SiTU / clamped SiLU GLU only");
        if (p.ng) {  // LAB: non-gated up tiles, h = relu(up)^2 in place
            cdef["SE_NG"] = "1";
        }
        if (hsplit) {  // LAB: h_local packed as [half][p][m'] (mt / mt_d down sub-blocks a gate/up sub-block)
            TT_FATAL(!p.nu && !(p.gu_rp && !p.gu_full_sync), "flat_routed_expert LAB: FLAT_LAB_MTD needs pairs, no row passes");
            cdef["SE_HSPLIT"] = std::to_string(p.mt_d);
        }
        if (const char* e = std::getenv("FLAT_LAB_PROF"); e != nullptr && e[0] == '1') {
            cdef["SE_LAB_PROF"] = "1";  // LAB: wait-time accounting (lab_prof.hpp)
        }
        if (p.hg) {  // half-width gate / up tiles: the face-wise activation
            cdef["SE_HG"] = "1";
        }
        if (p.nu) {  // 16-column units per core (RT 1: the core's first unit odd)
            cdef["SE_HG_NU"] = std::to_string(p.nu);
            cdef["SE_HPC"] = std::to_string(p.hpc);
        }
        // one kernel set per up tiles a core (LAB FLAT_LAB_NG_SPLIT: uneven; else one set, np = p.np): the weight block
        // (SE_GU_BLK, CT slot), the h slice width (CT NP) and the h_local / weight ring CBs follow the core's np
        struct GuKernels {
            KernelHandle kr, kf, kc;
        };
        std::map<uint32_t, GuKernels> guk;
        std::map<uint32_t, std::vector<CoreCoord>> gu_by_np;
        for (uint32_t r = 0; r < n_rd; ++r) {
            for (uint32_t j = 0; j < p.r_; ++j) {
                gu_by_np[p.lab_np(j)].push_back(p.gu[p.gu_at(r, j)]);
            }
        }
        const bool lab_split = !p.lab_split.empty();
        for (const auto& [npg, cores] : gu_by_np) {
            const uint32_t slot_g = lab_split ? kKBlk * npg : p.slot;
            TT_FATAL(slot_g % p.gu_pieces == 0, "flat_routed_expert LAB: {} weight pieces of a {}-tile block", p.gu_pieces, slot_g);
            Defines rdef = gu_reader_def, fdef = gu_def;
            rdef["SE_GU_BLK"] = fdef["SE_GU_BLK"] = std::to_string(slot_g * w_tile);
            if (lab_split) {
                rdef["SE_LAB_IT"] = std::to_string(It);
            }
            auto rct = gu_reader_ct;
            rct[3] = slot_g;
            rct[15] = npg;
            GuKernels k{};
            k.kr = dm("gate_up_core_reader.cpp", cores, DataMovementProcessor::RISCV_0, NOC::NOC_1, rct, rdef);
            k.kf =
                dm("gate_up_x_forwarder.cpp",
                   cores,
                   DataMovementProcessor::RISCV_1,
                   NOC::NOC_0,
                   {p.x_slots, x_bytes, x_pieces, XARR, SFREE, 2, 3, X_FWD_DEPTH, p.nsb * p.sbt / kKBlk, MT},
                   fdef);
            k.kc = cp("gate_up_compute.cpp", cores, {kKBlk, MT, p.nk_gu, slot_g, npg, p.ring_g}, cdef, true, p.gu_full_sync);
            program.kernels[k.kc].named_compile_time_args = {{kExpertActivationArgName, cfg.activation}};
            program.kernels[k.kr].common_runtime_args =
                head_xy;  // (the down chain heads' xy: the same on every gate/up core)
            guk[npg] = k;
        }
        for (uint32_t r = 0; r < n_rd; ++r) {
            for (uint32_t j = 0; j < p.r_; ++j) {
                const uint32_t ci = p.gu_at(r, j);
                const CoreCoord gc = p.gu[ci];
                const uint32_t cg_ = r * p.rg + j;  // (the core's column group)
                const GuKernels& K = guk.at(p.lab_np(j));
                const KernelHandle kr = K.kr, k_x_forwarder = K.kf, kc = K.kc;
                Args a;
                // the grant counter's semaphore id, column group (LAB split: the first h K-tile), chain heads, GATH,
                // h_all, head xy
                a.lit(GRANT).lit(lab_split ? p.lab_k0(r, j) : cg_).lit(head_xy.size()).lit(GATH).a(FlatAddr::Arena, p.h_off).cat(dyn);
                // the gate/up weight reads (gate_up_weight_read.hpp, on this core's NCRISC): weights, bank, this core's
                // first block (slot region + block j), chunk bytes, landing ring (the arena's start)
                Args gw;
                gw.a(FlatAddr::GateUp)
                    .lit(r % banks)
                    .lit((r / banks) * p.region_bytes +
                         (lab_split ? kKBlk * (p.lab_k0(r, j) - r * p.lab_slot_sum()) : j * p.slot) * w_tile)
                    .lit((lab_split ? kKBlk * p.lab_slot_sum() : p.rg * p.slot) * w_tile)
                    .a(FlatAddr::Arena, 0);
                add_rt(kr, gc, a);
                // x ring, predecessor (+ its free word's sem), successor, relay + this core's word there
                Args f;
                f.a(FlatAddr::Arena, p.x_off)
                    .lit(xlink[ci].pred)
                    .lit(SFREE)
                    .lit(xlink[ci].succ0)
                    .lit(pk(p.relays[p.rect_of(gc)]))
                    .a(FlatAddr::Words, 0);
                f.cat(gw);
                add_rt(k_x_forwarder, gc, f);
                set_runtime_args(program.kernels[kc], gc, std::vector<uint32_t>{(cg_ * p.nu) & 1u});
            }
        }
    }

    // down cores, one kernel set per column width
    std::map<uint32_t, std::vector<uint32_t>> dgroups;
    for (uint32_t d = 0; d < ND; ++d) {
        dgroups[p.pcds[d]].push_back(d);
    }
    for (const auto& [pw, ds] : dgroups) {
        const uint32_t kd = FlatRoutedExpertPlan::kd_of(pw, It), nblk = It / kd, slot = kd * pw;
        const uint32_t ring = static_cast<uint32_t>(std::nearbyint(p.dring * nblk)), out = MTD * pw;
        std::vector<CoreCoord> cores;
        for (uint32_t d : ds) {
            cores.push_back(p.down[d]);
        }
        // row-major y written from the NCRISC on its NOC (down_weight_reader.cpp) instead of the BRISC, whose NOC
        // carries the h chain: bfp8 x + bf16 h at M 512 / 2048 / 5120 -9 / -9 / -11%, bfp8 / bfp8 -4 / -1 / -0%; +1%
        // (~0.4 us) at M <= 64. The h chain / y writes (BRISC) on NOC1, the down-weight reads (NCRISC) on NOC0.
        const bool y_nc = yrm;
        const Defines ync = y_nc ? Defines{{"SE_Y_NC", "1"}} : Defines{};
        TT_FATAL(
            !cfg.cmb_rt || y_nc, "flat_routed_expert: a combine overlap writes y from the down NCRISC (row-major)");
        // the y writer's (down_weight_reader) own args: down weights, bank, rotation, the schedule args, y, column 0;
        // then its writer index (SE_CMB_WIDX)
        const uint32_t w_widx = 3 + static_cast<uint32_t>(dyn.v.size()) + 2;
        auto plus = [](Defines a, const Defines& b) {
            a.insert(b.begin(), b.end());
            return a;
        };
        const auto kr =
            dm("down_core_writer.cpp",
               cores,
               DataMovementProcessor::RISCV_0,
               NOC::NOC_1,
               {2,    p.h_tiles, h_tile, H_PIECES, 16, out, VD, SD,   ngu,   ND,    HARR, HSFREE,
                GATH, DONE,      GO,     p.hbuf,   MTD, pw, Ht, GATH, GATH1, GATH2, E},
               plus(yrm_def(dyn_def_d, pw), ync));
        const auto kw =
            dm("down_weight_reader.cpp",
               cores,
               DataMovementProcessor::RISCV_1,
               NOC::NOC_0,
               {1, slot, w_tile, E * nblk, DW_BATCH, E, MTD, pw, Ht},
               plus(
                   plus(
                       y_nc ? plus(plus(yrm_def(dyn_def_d, pw), ync), cmb_def_at(w_widx)) : dyn_def_d,
                       Defines{{"SE_DW_ROT", std::to_string(banks)}}),
                   [&] {
                       Defines d = cfg.cmb_rt ? Defines{{"SE_DW_RING", std::to_string(ring)},
                                                        {"SE_CMB_WIDX", std::to_string(w_widx)}}
                                              : Defines{{"SE_DW_RING", std::to_string(ring)}};
                       if (p.rn_dn) {  // LAB: g tiles per expert, each row's partial into its slot
                           d["SE_RN"] = "1";
                           d["SE_RN_ADDR"] = std::to_string(lab_route_norm_dn().addr);
                           d["SE_RN_PB"] = std::to_string(kRnPartialBytes);
                           if (const char* e = std::getenv("FLAT_LAB_RN_SKIP"); e != nullptr && *e) {
                               d["SE_RN_SKIP"] = e;  // (LAB timing only: 2 no partial writes)
                           }
                       }
                       return d;
                   }()));
        program.kernels[kr].common_runtime_args = gu_xy;  // (the gate/up cores' xy: the same on every down core)
        const auto kc =
            cp("down_compute.cpp",
               cores,
               {MTD, It, kd, pw, E, SD, slot, ring},
               [&] {  // LAB: wait-time accounting (lab_prof.hpp)
                   auto dd = yrm_def(dyn_def_d);
                   if (const char* e = std::getenv("FLAT_LAB_PROF"); e != nullptr && e[0] == '1') {
                       dd["SE_LAB_PROF"] = "1";
                   }
                   if (p.rn_dn) {
                       dd["SE_RN"] = "1";
                       if (const char* e = std::getenv("FLAT_LAB_RN_SKIP"); e != nullptr && *e) {
                           dd["SE_RN_SKIP"] = e;  // (LAB timing only: 1 no SFPU squares / g)
                       }
                   }
                   return dd;
               }(),
               cfg.down_fp32,
               cfg.down_fp32);
        for (uint32_t d : ds) {
            const CoreCoord dc = p.down[d];
            const uint32_t pred = p.d_pred.contains(d) ? pk(p.down[p.d_pred.at(d)]) : 0;
            const uint32_t succ = p.d_succ.contains(d) ? pk(p.down[p.d_succ.at(d)]) : 0;
            Args a;
            a.a(FlatAddr::Arena, p.h_off)
                .lit(pred)
                .lit(succ)
                .lit(coord_xy)
                .lit(d == 0 ? 1 : 0)
                .lit(ngu)
                .a(FlatAddr::Y)
                .lit(p.col0s[d])
                .a(FlatAddr::Done)
                .lit(d)
                .cat(dyn);
            add_rt(kr, dc, a);
            Args w;
            w.a(FlatAddr::Down).lit(d % banks).lit(d * p.wd_rot_region).cat(dyn);
            if (y_nc) {
                w.a(FlatAddr::Y).lit(p.col0s[d]);
            }
            add_rt(kw, dc, y_nc ? add_writer_rt(kw, dc, w, w_widx) : w);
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
        // (the CB's handle until finalize_flat_handles: its index in the descriptor's cbs)
        sv.arena_cbs.emplace_back(program.cbs.size(), off);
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
            arena_cb(16, p.o_off, bytes, cores, bfp8, kBf8Tile);
            return;
        }
        TT_FATAL(yrm_rows(pw) >= 1, "flat_routed_expert: row-major y: no room for one row tile");
        arena_cb(16, p.o_off, yrm_rows(pw) * pw * 2048, cores, tt::DataFormat::Float16_b, 2048);
    };
    // (the read / tilize CBs on the helper relays only: the primaries read nothing - their arena there is free)
    const std::vector<CoreCoord> helper_relays(p.relays.begin() + NR, p.relays.end());
    arena_cb(0, 0, kRmChunks * 32 * p.seg, helper_relays, tt::DataFormat::Float16_b, p.seg);
    arena_cb(1, p.sb_off, kSbSlots * MT * p.sbt * x_tile, helper_relays, xf, x_tile);
    if (p.lab_split.empty()) {
        arena_cb(1, 0, p.ring_g * p.slot * w_tile, p.gu, wf, w_tile);
        arena_cb(3, p.hl_off, p.hbuf * MT * p.hpc * h_tile, p.gu, hf, h_tile);
    } else {  // LAB: per up tiles a core (each CB's FIFO the size its kernels wrap at)
        std::map<uint32_t, std::vector<CoreCoord>> by_np;
        for (uint32_t r = 0; r < n_rd; ++r) {
            for (uint32_t j = 0; j < p.r_; ++j) {
                by_np[p.lab_np(j)].push_back(p.gu[p.gu_at(r, j)]);
            }
        }
        for (const auto& [npg, cores] : by_np) {
            arena_cb(1, 0, p.ring_g * kKBlk * npg * w_tile, cores, wf, w_tile);
            arena_cb(3, p.hl_off, p.hbuf * MT * npg * h_tile, cores, hf, h_tile);
        }
    }
    arena_cb(0, p.x_off, p.x_slots * x_bytes, p.gu, xf, x_tile);
    arena_cb(16, p.hp_off, 2048, p.gu, tt::DataFormat::Float16_b, 2048);
    arena_cb(2, p.h_off, p.hbuf * p.h_tiles * h_tile, p.down, hf, h_tile);
    for (const auto& [pw, ds] : dgroups) {
        const uint32_t kd = FlatRoutedExpertPlan::kd_of(pw, It);
        const uint32_t ring = static_cast<uint32_t>(std::nearbyint(p.dring * (It / kd)));
        std::vector<CoreCoord> cores;
        for (uint32_t d : ds) {
            cores.push_back(p.down[d]);
        }
        arena_cb(1, 0, ring * kd * pw * w_tile, cores, wf, w_tile);
        out_cb(cores, pw, 2 * MTD * pw * kBf8Tile);
        if (p.rn_dn) {  // LAB: the route norm's CBs (down_compute.cpp / down_weight_reader.cpp / y_row_major.hpp SE_RN)
            TT_FATAL(yrm && cfg.down_fp32 && yrm_rows(pw) <= 2, "flat_routed_expert LAB: the down-core route norm "
                     "needs row-major y, fp32 DEST, <= 2 row tiles in flight");
            uint32_t o = p.rn_off;
            arena_cb(8, o, 2 * pw * 2048, cores, tt::DataFormat::Float16_b, 2048);  // (g: 2 entries' tiles)
            o += (2 * pw * 2048 + 63) / 64 * 64;
            arena_cb(11, o, yrm_rows(pw) * 4096, cores, tt::DataFormat::Float32, 4096);  // (the rows' partial sums)
        }
    }
    // (meta and the dynamic counts: one offset on every arena core, past every role's own bytes - the plan's sizes)
    TT_FATAL(
        meta_bytes == p.meta_bytes && 4 * dyn_half == p.dyn_bytes,
        "flat_routed_expert: CB 6 / 7 sizes {} / {} B differ from the plan's {} / {} B",
        meta_bytes,
        4 * dyn_half,
        p.meta_bytes,
        p.dyn_bytes);
    // (on the cells that run kernels: the idle / spare cells' arena is free - FlatRoutedExpertPlan::free_l1)
    const auto work_cores = p.work_cores();
    arena_cb(6, p.meta_off, meta_bytes, work_cores, tt::DataFormat::UInt32, meta_bytes);
    arena_cb(7, p.dyn_off, 4 * dyn_half, work_cores, tt::DataFormat::UInt32, 4 * dyn_half);
    return sv;
}

void finalize_flat_handles(
    tt::tt_metal::Program& program, FlatProgramHandles& handles, const FlatRoutedExpertInputs& t) {
    // (a CB's handle in the descriptor is its index in its cbs: the program's CB built from it, in that order)
    const auto circular_buffers = program.circular_buffers();
    for (auto& [cb, off] : handles.arena_cbs) {
        cb = circular_buffers.at(cb)->id();
    }
    override_flat_routed_expert_addresses(program, handles, t);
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

void override_flat_routed_expert_addresses(
    tt::tt_metal::Program& program, const FlatProgramHandles& handles, const FlatRoutedExpertInputs& t) {
    ZoneScopedN("flat_routed_expert: override addresses");
    using namespace tt::tt_metal;
    const auto addr = flat_source_addresses(t);
    // (a source's args - the arena's CBs with it - only when its address differs from the one they were last written
    // with: FlatProgramHandles::last)
    std::array<bool, static_cast<size_t>(FlatAddr::Count)> moved{};
    for (size_t s = 0; s < moved.size(); ++s) {
        moved[s] = handles.last[s] != addr[s];
        handles.last[s] = addr[s];
    }
    for (const auto& pa : handles.patches) {
        if (moved[size_t(pa.src)]) {
            GetRuntimeArgs(program, pa.kernel, pa.core)[pa.index] = addr[size_t(pa.src)] + pa.offset;
        }
    }
    if (moved[size_t(FlatAddr::Arena)]) {
        for (const auto& [cb, off] : handles.arena_cbs) {
            UpdateDynamicCircularBufferAddress(program, cb, *t.arena.buffer(), off);
        }
    }
}

FlatRoutedExpertConfig with_combine_overlap(FlatRoutedExpertConfig cfg, const FlatRoutedExpertPlan& plan, bool y_l1) {
    cfg.y_row_major = true;
    // (the writers report local experts in slot order, with cumulative counts: combine_done.hpp)
    cfg.cmb_rt = 48 + static_cast<uint32_t>(plan.gu.size()) + 2 * cfg.experts_per_chip;
    cfg.y_l1 = y_l1;
    return cfg;
}

namespace {
template <typename Rt>
void fill_combine_report(
    const FlatProgramHandles& handles, const FlatRoutedExpertConfig& cfg, const FlatCombineReport& report, Rt rt_of) {
    using namespace tt::tt_metal;
    TT_FATAL(cfg.cmb_rt > 0, "flat_routed_expert: set_flat_combine_report on a program built without cmb_rt");
    TT_FATAL(
        report.l1_args.size() <= kFlatYL1Args,
        "flat_routed_expert: {} L1 hand-off args > {}",
        report.l1_args.size(),
        kFlatYL1Args);
    TT_FATAL(cfg.y_l1 || report.l1_args.empty(), "flat_routed_expert: L1 hand-off args without y_l1");
    // the report + L1 hand-off and the writer index: each writer's own args (y_report_arg on, y_widx_arg)
    uint32_t widx = 0;
    for (const auto& [k, core] : handles.y_writers) {
        auto& a = rt_of(k, core);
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
}  // namespace

void set_flat_combine_report(
    tt::tt_metal::Program& program,
    const FlatProgramHandles& handles,
    const FlatRoutedExpertConfig& cfg,
    const FlatCombineReport& report) {
    if (handles.args_in_dram) {
        // (the writers' args - the report among them - are in the caller's per-chip DRAM tables, their address args
        // fixups whose sources the caller rewrites on a hit: nothing per core or per chip to write here)
        return;
    }
    fill_combine_report(
        handles, cfg, report, [&](tt::tt_metal::KernelHandle k, const CoreCoord& c) -> tt::tt_metal::RuntimeArgsData& {
            return tt::tt_metal::GetRuntimeArgs(program, k, c);
        });
}

void set_flat_combine_report(
    tt::tt_metal::ProgramDescriptor& program,
    const FlatProgramHandles& handles,
    const FlatRoutedExpertConfig& cfg,
    const FlatCombineReport& report) {
    TT_FATAL(!handles.args_in_dram, "flat_routed_expert: set_flat_combine_report on a descriptor after its args moved");
    fill_combine_report(
        handles, cfg, report, [&](tt::tt_metal::KernelHandle k, const CoreCoord& c) -> std::vector<uint32_t>& {
            for (auto& [core, a] : program.kernels[k].runtime_args) {
                if (core == c) {
                    return a;
                }
            }
            TT_THROW("flat_routed_expert: writer core {} has no args", c.str());
        });
}

std::vector<tt::tt_metal::CoreCoord> flat_y_writers(const FlatRoutedExpertPlan& plan) {
    std::map<uint32_t, std::vector<uint32_t>> dgroups;
    for (uint32_t d = 0; d < plan.down.size(); ++d) {
        dgroups[plan.pcds[d]].push_back(d);
    }
    std::vector<tt::tt_metal::CoreCoord> out;
    for (const auto& [pw, ds] : dgroups) {
        for (const uint32_t d : ds) {
            out.push_back(plan.down[d]);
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
        auto handles =
            add_flat_routed_expert_program(desc, mesh_device, cfg, *flat_routed_expert_plan(mesh_device, cfg), t);
        tt::tt_metal::Program program(desc);
        finalize_flat_handles(program, handles, t);
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(handles));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void FlatRoutedExpertProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached, const FlatRoutedExpertParams&, const FlatRoutedExpertInputs& t, Tensor&) {
    for (auto& [range, sv] : cached.shared_variables) {
        override_flat_routed_expert_addresses(cached.workload.get_programs().at(range), sv, t);
    }
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
