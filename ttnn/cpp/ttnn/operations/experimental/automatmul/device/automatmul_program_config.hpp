// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul program configs: one struct per execution mode, as ttnn.matmul's MatmulMultiCoreReuse*ProgramConfig.
// Passed from Python (bindings) or chosen by the planner (auto-select) when none is given. A config fixes the program
// structure; the factory derives everything else (blocking, rings, placements) from it, the weight and the call, exactly
// as the Python builders do (parity: cpp-op/parity).

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace ttnn::experimental::prim::automatmul {

// How a band's activation senders multicast (BANDS variant "act"):
//   OneRect: one group per band multicasting one rectangle across the middle DRAM column;
//   Split:   one group, the band's two side rectangles in turn (AMM_ONERECT=0);
//   Aside:   one group per side rectangle, both multicasting at once.
enum class BandsActGroups : uint8_t { OneRect = 0, Split = 1, Aside = 2 };

// BANDS(P, cs, ks): weight streaming, the decode and mid-M family (_bands.py program5).
struct AutomatmulBandsProgramConfig {
    uint32_t P = 1;       // row bands (each computes an M slice)
    uint32_t cs = 1;      // cores per strip (column split)
    uint32_t ks = 1;      // K split (P = 1 only): bands over K, band 0 adds the partials
    uint32_t tile_h = 32; // activation tile height the program runs on (8, 16, 32; 16 on a 32-row input = half view)
    bool swap = false;    // NoC0 to the activation (else NoC1)
    BandsActGroups act = BandsActGroups::OneRect;
    bool compact = false;                 // P = cs = ks = 1: strip cores in one compact block
    std::optional<uint32_t> l1b_kb;       // a smaller CB budget (KB) than the default (priced variant "l1b")

    static constexpr auto attribute_names =
        std::forward_as_tuple("P", "cs", "ks", "tile_h", "swap", "act", "compact", "l1b_kb");
    auto attribute_values() const { return std::forward_as_tuple(P, cs, ks, tile_h, swap, act, compact, l1b_kb); }
};

// NWT-3: the batched mode's variant flags for second operands and outputs in L1 (Automatmul2DChunk::bl1; DESIGN 2.43
// NWT-3). A DRAM weight / output never takes them (its paths stay as they are: krn owns the DRAM writers).
inline constexpr uint32_t BL1_TT2 = 1;      // L1 weight: tt-metal's in1 read (two slots: read, barrier, push)
inline constexpr uint32_t BL1_WFLUSH = 2;   // L1 output: each subblock flushed, one write barrier at the kernel end
inline constexpr uint32_t BL1_SPLIT = 4;    // L1 weight: the NoC1 RISC reads the odd tiles of every block (with TT2)
inline constexpr uint32_t BL1_INPLACE = 8;  // L1 weight sharded by batch: each core's shard is its in1 CB
// NWT R1 / SPM (DESIGN.md 2.43 R1): sparse_matmul on the batched mode's program shape (Automatmul2DChunk::sparse). The
// item space of kernels/amm_sparse.h: T items over the mask's pages (rows of E bf16 entries; t = r E + e; in0 batch r
// when D0 = E (b-sparse), t when D0 = 1 (a-sparse, both)), or the index row's k ids over the outer batches (indexed:
// T = rows x k, expert ids[t mod k], in0 batch t / k (D0 = k) or t (D0 = 1)).
struct AutomatmulSparse {
    uint32_t T = 0;           // items
    uint32_t E = 1;           // entries per mask row (the weight's experts)
    uint32_t D0 = 1;          // 1: in0 batch = t; else in0 batch = the row (mask) / t / k (indexed)
    uint32_t pages = 1;       // mask rows (1: the index row)
    uint32_t page_bytes = 0;  // bytes of a mask row / the index row
    uint32_t k = 0;           // indexed: ids (0: mask mode)
    bool a_sparse = false;    // (informational: the call's is_input_a_sparse)
    bool zero_fill = false;   // an expanded output: the inactive slots written as zeros
    uint32_t cap = 0;         // a compact output [1, nnz, M, N]: nnz slots, item j of group g at slot g + j G
    bool res = false;         // SPM: the resident activation (the in0 CB holds the row block; same-row items replay)
    uint32_t in1_slots = 0;   // SPM2: the weight's read-ahead slots (plan_sparse; 0: sparse_in1_slots' default)
    bool mc = false;          // SPM2: the activation multicast along each group's row segment (one reader per group)
    uint32_t vc = 0;          // SPM4: a DRAM-interleaved weight's read VCs: 0 VC 1, 1 bank & 3, 2 crossing-free per door
    bool frd = false;         // SPM4: a DRAM-interleaved weight's reads grouped by bank, stateful (AMM_SP_FASTRD)
    bool bal = false;         // DOOR5: the item ranks row-balanced over the groups (sparse_rank_masks; kernels sp_P)

    static constexpr auto attribute_names = std::forward_as_tuple(
        "T", "E", "D0", "pages", "page_bytes", "k", "a_sparse", "zero_fill", "cap", "res", "in1_slots", "mc", "vc", "frd",
        "bal");
    auto attribute_values() const {
        return std::forward_as_tuple(T, E, D0, pages, page_bytes, k, a_sparse, zero_fill, cap, res, in1_slots, mc, vc, frd,
                                     bal);
    }
};
// DOOR5 (DESIGN 2.90): the row-balanced sparse distribution. When the doors are backlogged, a DRAM reader's share of
// them falls with its row's rank below the top row of the program's grid (NoC0 Y+ order: physical y = logical row + 2,
// the top active row the highest), the same at every door and with per-bank VCs (Galaxy 296515: rowp rpa / rpc, one
// bank per core, and sparse dshn, all banks per core, 4 VC arms each). Measured blocks per kcycle per row, normalised to
// the top row and averaged over rpa (8 rows) / dshn (8) / rpc (6) / dshh (4): rank 0 1.00, 1 0.84, 2 0.56, 3 0.46,
// 4 0.29, 5 0.21, 6 and below 0.20. [M]
inline double sparse_row_rate(uint32_t rank_from_top) {
    static constexpr double R[] = {1.00, 0.84, 0.56, 0.46, 0.29, 0.21, 0.20};
    return R[rank_from_top < 6 ? rank_from_top : 6];
}
// The program's core of column part x of group g (build_sparse_program's placement): mc, each group on a row segment
// (gpr = gx / s groups a row, part x at (g % gpr) s + s - 1 - x); else core i = g s + x row-major on gx columns.
inline std::pair<uint32_t, uint32_t> sparse_core(uint32_t x, uint32_t g, uint32_t s, uint32_t gx, bool mc) {
    const uint32_t gpr = std::max<uint32_t>(1, gx / s);
    return mc ? std::pair<uint32_t, uint32_t>{(g % gpr) * s + (s - 1 - x), g / gpr}
              : std::pair<uint32_t, uint32_t>{(g * s + x) % gx, (g * s + x) / gx};
}
// Each group's rate: its slowest core's row (every core of a group takes the group's items). Empty when the groups sit
// on one row (nothing to balance).
inline std::vector<double> sparse_group_rates(uint32_t s, uint32_t G, uint32_t gx, bool mc) {
    std::vector<uint32_t> lo(G, 0), hi(G, 0);
    uint32_t top = 0, bot = ~0u;
    for (uint32_t g = 0; g < G; ++g) {
        lo[g] = ~0u;
        for (uint32_t x = 0; x < s; ++x) {
            const uint32_t y = sparse_core(x, g, s, gx, mc).second;
            lo[g] = std::min(lo[g], y);
            hi[g] = std::max(hi[g], y);
            top = std::max(top, y);
            bot = std::min(bot, y);
        }
    }
    if (G == 0 || top == bot) {
        return {};
    }
    std::vector<double> r(G);
    for (uint32_t g = 0; g < G; ++g) {
        r[g] = sparse_row_rate(top - lo[g]);  // (the group's lowest row is its slowest)
    }
    return r;
}
// The rank masks: P = 32 positions apportioned to the groups in proportion to their rates (largest remainder, at least
// one each), then laid out in smooth weighted round-robin order (every prefix of the period is near proportional, so a
// small active count still goes to the fast rows first); mask[g] bit c set when position c is group g's. P = 0
// (uniform, rank r to group r mod G) when there is nothing to balance or more than 32 groups.
struct SparseRankMasks {
    uint32_t P = 0;
    std::vector<uint32_t> mask;
    // the items group g takes of A active ones (ranks 0 .. A - 1)
    uint32_t items(uint32_t g, uint32_t A, uint32_t G) const {
        if (P == 0) {
            return g < A ? (A - g + G - 1) / G : 0;
        }
        uint32_t n = uint32_t(__builtin_popcount(mask[g])) * (A / P);
        for (uint32_t c = 0; c < A % P; ++c) {
            n += (mask[g] >> c) & 1u;
        }
        return n;
    }
};
inline SparseRankMasks sparse_rank_masks(const std::vector<double>& rate) {
    SparseRankMasks m;
    const uint32_t G = uint32_t(rate.size());
    constexpr uint32_t P = 32;
    if (G < 2 || G > P) {
        return m;
    }
    double sum = 0.0;
    for (double r : rate) {
        sum += r;
    }
    std::vector<uint32_t> w(G, 1);
    std::vector<double> rem(G, 0.0);
    uint32_t left = P - G;
    {
        uint32_t used = 0;
        for (uint32_t g = 0; g < G; ++g) {
            const double want = std::max(0.0, rate[g] / sum * double(P) - 1.0);
            const uint32_t f = std::min<uint32_t>(uint32_t(want), left - used);
            w[g] += f;
            used += f;
            rem[g] = want - double(f);
        }
        left -= used;
    }
    while (left > 0) {  // largest remainder (ties: the lower group)
        uint32_t b = 0;
        for (uint32_t g = 1; g < G; ++g) {
            if (rem[g] > rem[b]) {
                b = g;
            }
        }
        ++w[b];
        rem[b] -= 1.0;
        --left;
    }
    m.P = P;
    m.mask.assign(G, 0u);
    std::vector<int64_t> cur(G, 0);
    for (uint32_t c = 0; c < P; ++c) {
        uint32_t b = 0;
        for (uint32_t g = 0; g < G; ++g) {
            cur[g] += int64_t(w[g]);
            if (cur[g] > cur[b] || (cur[g] == cur[b] && w[g] > w[b])) {
                b = g;
            }
        }
        cur[b] -= int64_t(P);
        m.mask[b] |= 1u << c;
    }
    return m;
}
// the scratch layout of kernels/amm_sparse.h build_list (build_sparse_program's CBs 6 / 7, cost2d::plan_sparse's L1):
// the rows at a 64 B stride, the lists (slot and aux, 2 B each per item; the in1 reader-writer also the inactive slots),
// 64 B for the fence's aligned scratch
inline uint32_t sparse_stride(uint32_t page_bytes) { return (page_bytes + 63) / 64 * 64; }
inline uint32_t sparse_scratch_bytes(uint32_t pages, uint32_t page_bytes, uint32_t T, bool in1rw) {
    return (pages * sparse_stride(page_bytes) + T * (in1rw ? 6u : 4u) + 64 + 63) / 64 * 64;
}
inline uint32_t sparse_stride(const AutomatmulSparse& sp) { return sparse_stride(sp.page_bytes); }
// SPM2: the in1 reader-writer's weight slots (amm_sp_in1rw.cpp keeps up to max(1, slots - 1) blocks in flight): 3 (one
// block ahead), 1 when a core reads a single block. Deeper read-ahead (up to 15, AutomatmulSparse::in1_slots, debug
// hook SP_FORCE) measured no gain on the decode cells it was meant for and up to +19 % on others (QB2 290513 vs 289656):
// not the default.
inline uint32_t sparse_in1_slots(uint32_t nblocks_total, uint32_t /*blk_tiles*/) { return nblocks_total <= 1 ? 1 : 3; }
inline uint32_t sparse_scratch_bytes(const AutomatmulSparse& sp, bool in1rw) {
    return sparse_scratch_bytes(sp.pages, sp.page_bytes, sp.T, in1rw);
}
// PV (DESIGN 2.43 PV): the NoCs swapped, as tt-metal's reuse program places them: the in0 RISC (RISCV_1) reads on NoC0,
// the in1 RISC (RISCV_0: weight reads, output writes) on NoC1. NoC0 routes X then Y, so a read's response reaches its
// reader down the reader's own column; NoC1 routes Y then X, so the responses to readers that share a grid row share
// that row's links (a row-shaped shard grid: P V's 8 heads on one row; exabox 286127 I0_READ 1572 cycles = the row
// link's 1221 flits + latency). Priced per assignment (cost2d l1_link_flits).
inline constexpr uint32_t BL1_N0 = 16;
// L1SAT (DESIGN 2.43 L1SAT): the batched program's cores column-major, as tt-metal's reuse program places them
// (split_work_to_cores, row_wise false): core i at (i / gy, i mod gy). Row-major packs 32 readers into three rows, whose
// links every response to them then shares; column-major spreads a row's readers over gy rows. A few rectangles (one
// dispatch core range per column). Not with INPLACE (the shard cores). Priced per placement (cost2d l1_link_flits).
inline constexpr uint32_t BL1_COL = 32;
// L1SAT (probe only, not planned): the batched program's cores strided over the rows: core i = j gx + x at (x, (st j + x) mod gy), st =
// gy / ceil(n / gx) for n cores, so a column's readers sit st rows apart (NoC0 brings responses down the reader's
// column) and a row's readers spread over the columns (NoC1 along the reader's row). Not with INPLACE.
inline constexpr uint32_t BL1_STRIDE = 64;

// One program of a 2D multicast call (_mm2d.program_2d; tt-metal's MatmulMultiCoreReuseMultiCastProgramConfig program
// reading the weight from the strip layout). A call runs its chunks as consecutive programs into one output.
struct Automatmul2DChunk {
    uint32_t Mt = 0, Nt = 0;    // this program's output block in tiles
    uint32_t mt0 = 0, nt0 = 0;  // its first row / column tile
    uint32_t ibw = 1;           // K block (tiles)
    uint32_t sub_h = 1, sub_w = 1;  // output subblock
    uint32_t rem = 0;           // remainder subblock width (pcn = q sw + rem, one-row subblocks)
    uint32_t pcm = 1, pcn = 1;  // per-core block (tiles)
    bool l1acc = true;          // packer L1 accumulation (when there are more than 2 K blocks)
    bool read_ahead = false;    // the strips in1 sender's 3-slot read-ahead
    uint32_t cb_budget = 1400 * 1024;
    bool in0_amm = false;       // automatmul's read-ahead in0 sender (else tt-metal's)
    bool tr = false;            // transposed orientation: M over the grid columns, N over the rows (PF)
    uint32_t nob = 1;           // output blocks of pcm rows per core along M (PF, AMM_NOB)
    uint32_t nobw = 1;          // ... of pcn columns along N (PF, AMM_NOBW)
    uint32_t bq = 0;            // NAT round 3: the batched mode: batches per core (0: not batched)
    uint32_t bg = 1;            // ... batch groups (cores: Nt / pcn columns x bg groups)
    uint32_t bl1 = 0;           // NWT-3: the batched mode's L1 variant flags (mm2d_program.hpp BL1_*; 0: none)
    std::optional<AutomatmulSparse> sparse;  // NWT R1: sparse_matmul (bq: the most items a group can get)
    // R2D (DESIGN 2.49): an in-place interleaved weight (WeightLayout::out_perm) read in natural column order, tile by
    // tile through its TensorAccessor (the il read), so each writer's columns are consecutive output columns (no
    // AMM_OUT_PERM_WB scatter over an L1-sharded output's shard cores). Only with out_perm; planned behind 2D_NATW.
    bool natw = false;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "Mt", "Nt", "mt0", "nt0", "ibw", "sub_h", "sub_w", "rem", "pcm", "pcn", "l1acc", "read_ahead", "cb_budget",
        "in0_amm", "tr", "nob", "nobw", "bq", "bg", "bl1", "sparse", "natw");
    auto attribute_values() const {
        return std::forward_as_tuple(
            Mt, Nt, mt0, nt0, ibw, sub_h, sub_w, rem, pcm, pcn, l1acc, read_ahead, cb_budget, in0_amm, tr, nob, nobw,
            bq, bg, bl1, sparse, natw);
    }
};

struct Automatmul2DProgramConfig {
    std::vector<Automatmul2DChunk> chunks;
};

// ROWS (_rowsmode.program): every core computes whole output rows, the weight distributed once and resident. The
// structure follows from the weight and M; the two fields are the debug hooks' read-ahead depths.
struct AutomatmulRowsProgramConfig {
    uint32_t act_ra = 1;    // astream_out's own-chunk read-ahead (ROWS_RA)
    uint32_t wdist_ra = 0;  // wdist read-ahead in blocks (WDIST_RA)

    static constexpr auto attribute_names = std::forward_as_tuple("act_ra", "wdist_ra");
    auto attribute_values() const { return std::forward_as_tuple(act_ra, wdist_ra); }
};

// L1S GATHER (_l1s.program_gather): the BANDS structure with the activation read from a sharded L1 input (and / or
// written to a sharded output); the shard geometries come from the tensors' memory configs.
struct AutomatmulGatherProgramConfig {
    AutomatmulBandsProgramConfig bands;
    std::optional<uint32_t> s_force;  // activation senders per band (experiments: plan="gather:S=n")

    static constexpr auto attribute_names = std::forward_as_tuple("bands", "s_force");
    auto attribute_values() const { return std::forward_as_tuple(bands, s_force); }
};

// Fused decode MLP (_mlp._run_fused): phase A = BANDS P1 over the paired gate | up weight with the SwiGLU epilogue into
// an L1 hidden, phase B = BANDS P1 over the down weight reading that hidden, merged into one program. The planner's
// choices: each phase's column split and variant, and the CB room split between them.
struct AutomatmulMlpProgramConfig {
    AutomatmulBandsProgramConfig phase_a;  // P = ks = 1
    AutomatmulBandsProgramConfig phase_b;  // P = ks = 1
    uint32_t room_a = 0, room_b = 0;       // CB bytes per core for each phase

    static constexpr auto attribute_names = std::forward_as_tuple("phase_a", "phase_b", "room_a", "room_b");
    auto attribute_values() const { return std::forward_as_tuple(phase_a, phase_b, room_a, room_b); }
};

// 1D activation multicast (_mode1d.program_1d): one in0 sender multicasting the whole activation into the bounding box
// of n = ceil(Nt / pcn) cores, each reading its own pcn weight columns from the strips and writing its output (DRAM
// outputs from the in0 RISC on NoC1, CLK G33).
enum class Placement1D : uint8_t { Blind = 0, Near = 1, Rows = 2 };
struct Automatmul1DProgramConfig {
    uint32_t Mt = 0, pcn = 1, ibw = 1, sub_h = 1, sub_w = 1, nslot0 = 2, nslot1 = 2;
    bool in0_amm = false;
    bool corner = true;
    Placement1D place = Placement1D::Blind;
    // die geometry the placement was priced on (_mode1d._geometry: east anchor, grid, physical columns)
    int east_anchor = 6;
    uint32_t geo_gx = 11, geo_gy = 10;
    std::vector<int> phys_x;  // empty: derived from the anchor
    // N14: an in-place DRAM-interleaved weight read tile by tile through its tensor accessor (tt-metal's read), output
    // in natural column order (no strip permutation); else the strip reads
    bool w_interleaved = false;
    // KRN7 (DESIGN.md 2.41): a DRAM output's fence: early (AMM_FENCE_EARLY: the banks written before the last subblock
    // fenced before its wait, no flush wait, one read barrier at exit) or flush-first; the planner's pick by price
    bool fence_early = false;
    // FAB (DESIGN.md 2.41 item 4; planned under the fabric bit only): the dedicated in0 sender core one row below the
    // box's SE corner (in0d_rd.cpp reads the activation on NoC0, in0d_mc.cpp multicasts it on NoC1)
    bool ded = false;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "Mt", "pcn", "ibw", "sub_h", "sub_w", "nslot0", "nslot1", "in0_amm", "corner", "place", "east_anchor",
        "geo_gx", "geo_gy", "phys_x", "w_interleaved", "fence_early", "ded");
    auto attribute_values() const {
        return std::forward_as_tuple(
            Mt, pcn, ibw, sub_h, sub_w, nslot0, nslot1, in0_amm, corner, place, east_anchor, geo_gx, geo_gy, phys_x,
            w_interleaved, fence_early, ded);
    }
};

// Later phases add the CCL configs (cpp-op/PORT_PLAN.md).
using AutomatmulProgramConfig = std::variant<
    AutomatmulBandsProgramConfig,
    Automatmul2DProgramConfig,
    AutomatmulRowsProgramConfig,
    AutomatmulGatherProgramConfig>;

}  // namespace ttnn::experimental::prim::automatmul
