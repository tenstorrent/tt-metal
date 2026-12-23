// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// What the program factories need besides the config: the weight's strip layout and die geometry (built by weight
// preparation: _bands.AutoMatmulWeight), the call's epilogue and the io placement. Plain data, no device: a factory is a
// pure function of these (so the parity harness runs it without hardware).

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tt::tt_metal {
class Buffer;  // NWT-3: CallIo::w_buffer (the in-place in1 CB)
}  // namespace tt::tt_metal

namespace ttnn::experimental::prim::automatmul {

using Core = std::pair<uint32_t, uint32_t>;  // logical (x, y)

struct Strip {
    uint32_t bank = 0;
    uint32_t j = 0;
    uint32_t w = 0;           // width in tiles (0: not computed)
    uint32_t c0 = 0;          // first output tile column
    uint32_t off_tiles = 0;   // offset in the bank shard of the first K row
    uint32_t row_stride = 0;  // bytes between K rows in DRAM; 0 = contiguous rows (strip layout)
};

enum class WeightDtype : uint8_t { BF16, BF8, BF4, FP32 };  // NAT-4: FP32 (4096 B tiles, unpacked to tf32 as tt-metal)
enum class Fidelity : uint8_t { LoFi, HiFi2, HiFi4 };

struct CallCache;  // native_matmul.cpp
namespace clk {
class ModelSlot;  // device/model/clock.hpp
}  // namespace clk

struct WeightLayout {
    uint32_t K = 0, N = 0, Kt = 0, Nt = 0;
    WeightDtype wdtype = WeightDtype::BF8;
    Fidelity fidelity = Fidelity::LoFi;
    uint32_t tb = 1088;  // bytes per weight tile
    bool pairs = false;  // SwiGLU gate / up tile pairs
    uint32_t n_half = 0;  // pairs: the logical gate width (the SwiGLU output width)
    uint32_t out_perm = 0;
    uint32_t kt8 = 0, kr = 0;
    uint32_t gx = 11, gy = 10;
    // ISR-7: the compute's Dst accumulates in fp32 (default); false = the caller's compute_kernel_config asked for
    // fp32_dest_acc_en=False (tt's model configs): a bf16 Dst and bf16 partials for a bf16 output (hw::dst_fp32)
    bool dst_fp32 = true;
    // CLK task 2 (DESIGN §2.47): the caller's compute_kernel_config asked math_approx_mode=False: a fused activation runs
    // tt-metal's fp32-accurate SFPU forms (hw::act_variant exact), not form H. A layout copy (automatmul_layout_numerics)
    // with its own plans; not in content_hash (the program hash has the activation's form bits, epi.act p2)
    bool act_exact = false;
    uint32_t num_devices = 1;  // devices the weight is on (an in-place interleaved weight on one die reads tile by tile)
    // NAT: a DRAM-interleaved weight read tile by tile through its TensorAccessor in natural column order (no strips):
    // ceil(N / 32) % 8 != 0 (a column's tiles change bank from one K row to the next), or stored [N, K] (trb: read
    // with the tile indices swapped and each tile transposed in the unpacker, as tt-metal's transpose_b). 1D / 2D only.
    bool il = false;
    bool trb = false;
    // NWT R2: the weight's tiles are stored transposed (ttnn.Tile((32, 32), transpose_tile=True): transpose within face
    // and of faces, e.g. gpt-oss's packed experts): tile indices natural, each tile transposed back in the unpacker
    // (matmul_block's transpose argument, as tt-metal's IN1_TRANSPOSE_TILE). Any layout: strips, tile by tile, batched.
    bool ttr = false;
    // the compute transposes each in1 tile (matmul_block's transpose, no row loop): [N, K] storage (trb) transposes
    // the tiles, transposed storage (ttr) transposes them back; both cancel, as tt-metal's get_matmul_tile flips the
    // transpose flag under transpose_b (matmul_utilities.cpp get_matmul_tile)
    bool tr_tiles() const { return trb != ttr; }
    // NAT round 3: a batched weight [1, B, K, N] (per head / per expert; il): B independent [K, N] matrices, batch b's
    // tile (k, n) at page (b Kt + k) Nt + n; the batched mode only
    uint32_t batch = 1;
    // NAT-14: a batched weight DRAM HEIGHT_SHARDED with whole batches per bank: bpb batches in each bank (0: interleaved)
    uint32_t bpb = 0;
    // NAT6 (F15 / F16): a DRAM-sharded weight read tile by tile (il) whose pages are not interleaved (an ND shard spec,
    // HEIGHT / BLOCK_SHARDED, a WIDTH_SHARDED layout other than tt-metal's 8 in-order banks, [N, K]): read through its
    // TensorAccessor only (no K-strip read: AMM_IN1_TRB8 assumes interleaved pages); priced as interleaved (DESIGN §4)
    bool dsh = false;
    // NAT8 (NAT6-2, DESIGN §2.73): the weight's tile width: 32, or 16 for a weight in 32x16 tiles (ttnn.Tile((32, 16)),
    // as tt-metal's matmul takes it): Nt = N / 16 pages of 32x16 tiles (tb their bytes, DRAM-aligned), read tile by
    // tile (il) by the 1D / 2D programs only; the output comes out in [th, 16] tiles (tt-metal's get_output_tile)
    uint32_t tw = 32;
    // NAT-4: a weight in L1 (interleaved or sharded; il, read tile by tile through its TensorAccessor): the number of
    // L1 banks its interleaved pages rotate over (the planner prices their serving instead of the DRAM channels);
    // 0: in DRAM
    uint32_t l1_banks = 0;
    uint32_t l1_shr = 0, l1_shc = 0;  // NAT-4: an L1-sharded weight's shard [rows, cols] in tiles (0: interleaved)
    // NWT-3: a batched weight L1-sharded by whole batches with shard width N (one shard column): l1_bps batches per
    // shard and the shard cores (logical, in shard order); the batched mode runs on them and takes each shard in place
    // as the in1 CB (0 / empty: interleaved, or not that layout)
    uint32_t l1_bps = 0;
    std::vector<Core> l1_shard_cores;
    // NWT-3: the die's L1 banks (an interleaved L1 batched weight): bank id -> logical core index y gx + x (the
    // allocator's shuffled bank map; tt-metal's l1_banking_allocator), for the L1-to-L1 streams' link loads
    std::vector<uint16_t> l1_bank_core;
    bool l1_il = false;  // PV: an L1 weight interleaved (its pages rotate over l1_bank_core; else sharded)
    // NAT-4: sub_device_id: plans and programs on the sub-device's worker rectangle; logical core (x, y) of a program is
    // die core (x + ox, y + oy). gx / gy are then the rectangle's size and co the rectangle's NoC coordinates.
    uint32_t ox = 0, oy = 0;
    bool subdev = false;  // NAT-4: a sub-device view (1D / 2D plans only: BANDS / ROWS / GATHER place by bank anchors)
    std::map<Core, std::array<uint32_t, 4>> co;   // logical -> (noc0 x, noc0 y, noc1 x, noc1 y)
    // (x, y, bank, j): bank's reader j. y: tt-metal's per-bank anchor row; x: the anchor's side on the column model
    // (HRV2: west banks from x 0, east banks from hw::model_east_anchor), + j
    std::vector<std::array<uint32_t, 4>> readers;
    // HRV2: the die row (logical) of each bank's tt-metal anchor, i.e. the die's DRAM view (-1: unknown). Unlike readers a
    // sub-device view keeps it whole: ILNOC1's row-sharing bank pair (mode1d_program.cpp) is the die's, not the
    // rectangle's
    std::array<int32_t, 8> bank_row{-1, -1, -1, -1, -1, -1, -1, -1};
    // HRV2 (DESIGN.md 2.53): the NoC0 column of each logical column x every plan is priced and placed on (a logical
    // core (x, y) at (phys_x[x], y + 2)): the column model hw::model_columns, the same on every die (planning does not
    // depend on the harvest). Empty (an offline record): cost::phys_columns' anchor rule. A sub-device view carries its
    // rectangle's columns.
    std::vector<int> phys_x;
    // HRV2: the physical columns of the mesh's dies (probe_geometry: tt-metal's harvest-aware NoC hop distances), one
    // entry per distinct layout, the first device's first; empty when not probed. HRV3 (DESIGN.md 2.115): the distances
    // fix a die's columns only up to a shift, so a die contributes every layout they fit (its true one among them; two
    // on a die whose grid uses neither column 7 nor 16, e.g. a p300c die with 7 and 14 harvested). Not in the content
    // hash and read by no plan, price or placement: the K5 / K6 / K7 broadcast guard checks each (cost::guard_geometries;
    // hang safety is per die), and it is a diagnostic. A sub-device view carries its rectangle's columns.
    std::vector<std::vector<int>> die_phys_x;
    std::vector<Strip> strips;                     // 8 banks x 4, bank-major

    std::vector<Strip> live() const {  // the computed strips (AutoMatmulWeight.G)
        std::vector<Strip> g;
        for (const auto& s : strips) {
            if (s.w) {
                g.push_back(s);
            }
        }
        return g;
    }
    // every field: part of the program-cache key of programs built from it (computed once; set every field first)
    uint64_t content_hash() const;
    mutable uint64_t cached_hash_ = 0;
    // the C++ call path's per-weight state (planned call signatures, the last call): native_matmul.cpp; not content
    mutable std::shared_ptr<CallCache> call_cache;
    // CAL (DESIGN §2.57): the clock model of the device the weight is on (die_contour.cpp model_slot, set with the
    // geometry: probe_geometry); its plans are priced under it. Null: an offline layout (the default model). Not content
    std::shared_ptr<clk::ModelSlot> clock;
};

// NWT R2: hw::mm_pair_cycles' `fast` argument for this weight: transposed in1 tiles run matmul_block (no row loop),
// otherwise the default rule (fast_mm(th) and sw >= sh)
inline std::optional<bool> mm_fast_of(const WeightLayout& w) {
    return w.tr_tiles() ? std::optional<bool>(false) : std::nullopt;
}

// A fused activation, normalised as _hw.act_key + act_variant: (op, p0, p1, p2), p2 carrying the implementation bits.
struct ActKey {
    std::string op;  // RELU, SWIGLU, GELU, GELU_TANH, TANH, SILU, RELU6, SIGMOID, HARDSIGMOID, HARDTANH
    uint32_t p0 = 0, p1 = 0, p2 = 0;
    bool operator==(const ActKey&) const = default;
};

// A call's activation / output dtype (NAT, 2026-12-04: bf8 / bf4 / fp32 activations are unpacked and bf8 / bf4
// outputs packed by the kernels; DESIGN.md §2.24).
enum class Dt : uint8_t { BF16, FP32, BF8, BF4 };

// GCL4 (C8): the most output chunks one call writes (Epilogue::ochunk), and the io index of chunk 1 (chunk c >= 1 at
// kIoChunk1 + c - 1; chunk 0 is the output, io 2). The io indices after the chunks start at kIoAfterChunks (GCL5's
// fused addcmul a / b go there)
inline constexpr uint32_t kMaxOutChunks = 8;
inline constexpr uint32_t kIoChunk1 = 5;
inline constexpr uint32_t kIoAfterChunks = kIoChunk1 + kMaxOutChunks - 1;
inline constexpr uint32_t io_of_chunk(uint32_t c) { return c == 0 ? 2u : kIoChunk1 + c - 1; }

struct Epilogue {
    std::optional<ActKey> act;
    Dt odt = Dt::BF16;  // the output's dtype (packed from the fp32 Dst)
    Dt idt = Dt::BF16;  // the activation's dtype (unpacked to SrcB as it is)
    // NAT: a fused bias (one bf16 tile row [N], added to the fp32 result before the activation; BANDS / GATHER)
    bool bias = false;
    Dt bdt = Dt::BF16;  // NAT: the bias's dtype (its CB format and tile bytes)
    // GCL5 (C9, DESIGN.md 2.76): tt-metal's fused addcmul after the bias, out = a + s (y + bias) b: a [M, N] (the
    // output's shape), b [M, N] or one row [1, N] (tern_brow); their dtypes (CB formats); s as fp32 bits. 2D only.
    bool tern = false, tern_brow = false;
    Dt tadt = Dt::BF16, tbdt = Dt::BF16;
    uint32_t tern_sc = 0x3f800000u;
    // NAT-4: transpose_a: the activation tensor is [K, M]; the 1D / 2D in0 reads swap the tile strides and compute
    // transposes each in0 tile (tt-metal's transpose_tile_block) before the matmul
    bool tra = false;
    // NAT12b: a row-major output (tt-metal's untilize_out / a ROW_MAJOR output_tensor): the compute packs each final
    // subblock row-major (pack_untilize_dest) and the writers write row pages (1D / 2D programs, interleaved output)
    bool rm = false;
    // NAT5: in0_column_offset (ttnn.linear's wider-input read): the activation is [.., M, ktf tiles] and its K columns
    // start at tile koff (the 1D / 2D tt in0 sender's row stride ktf, start tile + koff); ktf 0: a is [.., M, K]
    uint32_t koff = 0, ktf = 0;
    // GCL4 (C8): the output is written as equal column chunks of ochunk tiles, each its own tensor (tt-metal's
    // chunks): chunk c of a 2D program at io_of_chunk(c); 0: one output
    uint32_t ochunk = 0;
    // GCL4 (two-tensor input): the activation is two tensors concatenated over K (tt-metal's two-tensor
    // minimal_matmul_strided_reduce_scatter_async x): K tiles [0, kspl) from the prefix (io 0, kspl tiles wide), [kspl,
    // Kt) from the suffix (io kIoKspl, Kt - kspl tiles wide); read by automatmul's 2D in0 sender (AMM_IN0_KSPL), every K
    // block inside one tensor (ibw divides kspl). 0: one activation tensor
    uint32_t kspl = 0;
    bool fp32_out() const { return odt == Dt::FP32; }
};

// GCL5 (C9): the io index of the fused addcmul's a (b: + 1): after the bias (3), the sparsity (4) and GCL4's C8 output
// chunks 1..7 (io 5..11), i.e. kIoAfterChunks (12). CallIo::ta_io carries it to the builders
inline constexpr uint32_t kIoTern = kIoAfterChunks;
// GCL4 (two-tensor input, Epilogue::kspl): the io index of the activation's K suffix, after the addcmul's a / b
inline constexpr uint32_t kIoKspl = kIoTern + 2;

// The io of one call as the factory sees it.
struct CallIo {
    uint32_t M = 0;
    uint32_t in_tile_h = 32;  // the input tensor's tile height
    bool in_l1 = false, out_l1 = false;
    bool in_sharded = false, out_sharded = false;  // NAT: L1-sharded tensors addressed through their TensorAccessor
    uint32_t a_addr = 0, w_addr = 0, out_addr = 0;
    uint32_t a_pstride = 0;  // NAT-4: the input buffer's aligned page size (0: its tile size); tiny block-float pages
    std::vector<uint32_t> a_accessor_ct, out_accessor_ct;  // TensorAccessorArgs(...).get_compile_time_args()
    uint32_t bias_addr = 0;                                 // NAT: the fused bias (io index 3)
    std::vector<uint32_t> bias_accessor_ct;
    uint32_t sp_addr = 0;                                   // NWT R1: the sparsity mask / index row (io index 4)
    std::vector<uint32_t> sp_accessor_ct;
    // GCL5 (C9): the fused addcmul's a / b (Epilogue::tern): addresses, accessors, io indices (a at ta_io, b at ta_io + 1)
    uint32_t ta_addr = 0, tb_addr = 0, ta_io = kIoTern;
    std::vector<uint32_t> ta_accessor_ct, tb_accessor_ct;
    // GCL4 (two-tensor input, Epilogue::kspl): the K suffix's address (io kIoKspl) and accessor args; kspl_acc: the in0
    // sender reads both tensors through their TensorAccessors (AMM_IN0_ACC: either sharded, or the two in different
    // buffer types); else both interleaved in one buffer type, walked by bank
    uint32_t a2_addr = 0;
    std::vector<uint32_t> a2_accessor_ct;
    bool kspl_acc = false;
    std::optional<uint32_t> cb_room;                       // L1 left for CBs (None: the full budgets)
    tt::tt_metal::Buffer* w_buffer = nullptr;              // NWT-3: the weight's buffer (an in-place in1 CB)
    std::string kernel_dir;                                // where automatmul's kernels live
    bool fabric = false;  // FAB (DESIGN.md 2.41 item 4): the fabric bit (NativeLaunch::fabric)
    // NAT12b: a row-major output's logical columns and its row pages' aligned bytes (0: a tiled output)
    uint32_t out_n = 0, out_rowb = 0;
};

}  // namespace ttnn::experimental::prim::automatmul
