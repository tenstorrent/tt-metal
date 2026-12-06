// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>
#include <variant>
#include <vector>

#include <tt_stl/reflection.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "mhc_post_ttnn_device_operation_types.hpp"  // cut_grid

namespace ttnn::operations::bringup::ds41::mhc_post_ttnn {

// ttnn.bringup.ds41.mhc_post(..., stats_weight=W) (deepseek_v41_flash_d_p P.14): the residual mix of mhc_post AND, in
// the same pass over the new streams X', this chip's partial row of the next mHC hc step:
//     stats[t, :]          = X'[t, :] @ W            (W (n*C, 32) fp32: the chip's slice of hc_fn^T, FPU matmul)
//     stats[t, n (n + 2)]  = sum_c X'[t, c]^2         (exact fp32 on the SFPU; replaces that column of X' @ W)
// = mhc_pre_pack(X' @ W, X'). A separate program (kernels mhc_post_stats_*): the op without stats_weight builds
// the program it always did.
struct MhcPostStatsParams {
    tt::tt_metal::ComputeConfigDescriptor compute_config;
    bool comb_transposed = true;
    uint32_t post_col = 0;  // P.19: post / comb column offsets (writer defines MHC_POST_POST_COL / _COMB_COL; 0 = off)
    uint32_t comb_col = 0;
    // Fork option max_grid (deepseek_v41_flash_d_p FIX.15, agent rule 18): the op runs on the rectangle (0, 0) ..
    // (max_grid.x - 1, max_grid.y - 1) of the device's compute grid. Default (none) = the whole grid. Hashed when set.
    std::optional<tt::tt_metal::CoreCoord> max_grid = std::nullopt;
    // Fork option collapse_pre (deepseek_v41_flash_d_p P.34, POST_COLLAPSE; false = off: every program, arg and hash as
    // before): the same pass also writes the next mHC step's inputs, y = sum_i pre_i X'_i (the collapse with the given
    // pre, tensor_args.collapse_pre columns 0..n-1; mhc_pre(collapse_pre=)'s arithmetic on the bf16 X') and, on
    // each row's root after the partials' sum, that step's hc = DeepSeek's coefficients + Sinkhorn of the stats row
    // (mhc_pre(deepseek=True)'s arithmetic). The scalars are runtime args patched on every call (not hashed).
    bool collapse = false;
    std::array<double, 3> hc_scale{};
    std::vector<double> hc_base;  // n (n + 2)
    double hc_inv_nc = 0.0;
    double hc_norm_eps = 1e-6;
    double hc_eps = 1e-6;
    uint32_t hc_sinkhorn_iters = 20;
    // Fork option norm_weight (deepseek_v41_flash_d_p P.35, NORM_IN_MHC; false = off: every program, arg and hash as
    // before; needs collapse): y_output holds rms_norm(y) * norm_weight instead of y, y = the bf16 collapse:
    // bf16(bf16(y) * rsqrt(sum bf16(y)^2 / C + rms_eps) * w), the statistic an exact fp32 SFPU sum (a spare column of
    // the partial rows, n (n + 2) + 1), rsqrt on each row's root, sent back to the row's units through the scratch.
    // The scalars are runtime args (not hashed).
    bool norm = false;
    double rms_inv_w = 0.0;
    double rms_eps = 1e-6;
    // Fork option feed_output (deepseek_v41_flash_d_p P.36, FFN_FEED; false = off: every program, arg and hash as
    // before; needs norm): the normalized y also goes, as the TP all-to-all of the MoE head's input would put it, into
    // feed_output on every chip of the chip's group along mesh axis feed_axis (the column split [G T, C / G]: chip p
    // of the group gets y's column block p, the rows of chip q at rows [q T, (q + 1) T)). The own block is written
    // locally by the units; the other blocks leave y_output (their staging) through per-chip port cores over the
    // fabric (one port per first-hop direction and link, the last 2 feed_links cores of the grid), with a ready fence
    // (global semaphore feed_sems[0]) and an arrival count (feed_sems[1], on port 0): the op ends when this chip's
    // feed_output is complete. One program for every chip: chip-dependent values (position, peers, sides, fabric
    // channels) come from a chip-independent table in the common args (the kernels find their chip in the fabric
    // routing table). The semaphore addresses are runtime args.
    bool feed = false;
    uint32_t feed_axis = 1;
    uint32_t feed_links = 1;
    std::array<uint32_t, 2> feed_sems{};
    // Fork option fast (deepseek_v41_flash_d_p P.83, MHC_POST_FAST; false = off: every program, arg and hash as before;
    // needs collapse): the same outputs from a pipelined program: the unit's columns stream in (a NoC transaction id a
    // column, the compute starts on the first), X' goes out a column at a time, the W block is read once a block (with
    // one unit a core: each of the block's RT cores reads 1 / RT of it and forwards it to the others through L1), the
    // coefficient tiles are built with plain word copies, the sum-of-squares tile is folded 32 -> 8 columns on the SFPU
    // before its transpose (DS41-222), and a root copies only the hc's n (n + 2) + 1 columns. Not bit-identical to off:
    // the sum of squares (stats column n (n + 2)) is summed in another fp32 order (and so the hc's rsqrt).
    bool fast = false;
    // Fork option v2 (deepseek_v41_flash_d_p PB.8, MHC_POST_V2; false = off: every program, arg and hash as before;
    // needs fast): (1) the feed's other-chip y tiles land straight in the port cores' L1 (no y_output DRAM staging, no
    // port DRAM re-read) when the landing fits; (2) with one unit a core and W shared, a block's RT cores sit in one
    // grid column (a vertical segment) and each core's W share goes to the others in ONE NoC multicast; (3) a root's hc
    // row transposes (row-major <-> coefficient-major) run on its SFPU (exact lane moves) instead of BRISC word copies.
    // Bit-identical to fast: the same values move, the sums keep their order.
    bool v2 = false;
    // Fork option feed_ports_beyond (deepseek_v41_flash_d_p PM.1, FFN_FEED_PORTS=beyond; false = off: every program,
    // arg and hash as before; needs feed): the feed's 2 feed_links port cores (fabric reader / sender, no matmul) sit
    // in the device grid's first column beyond max_grid (bottom up; the same logical cores on every chip) instead of
    // inside max_grid, so the units split over the whole max_grid. Where the device has no such column (max_grid
    // absent or as wide as the grid) the ports stay inside the grid (the off placement). Bit-identical: data moves.
    bool feed_beyond = false;
    // Fork option tail_v2 (deepseek_v41_flash_d_p MP.2, MHC_POST_TAIL=v2; false = off: every program, arg and hash as
    // before; needs fast, v2 and norm): the call's tail after the units' data. (1) Each column's y collapse runs in the
    // mix's DEST window (the bf16 rounding of X' on the SFPU, the packer's ties-away rounding, bit for bit) instead of
    // a second window re-reading the packed X' tiles; (2) the units split over the cores in reverse grid order, so the
    // last blocks sit on the cores whose reads land last; (3) with one rooted row a root, each partial lands in its
    // root's L1 (a flag word a block, armed by the root at start) and the root sums them in block order as they land,
    // in groups of up to 7 a DEST window; (4) the root writes each row's rstd as the units' rstd tile (SFPU lane
    // broadcasts) and sends its first 1 KB (no per-unit word layout); its hc transposes run after the rstd went out.
    // Bit-identical to off: every sum keeps its order.
    bool tail_v2 = false;
    // Fork option roots_beyond (MP.2; needs tail_v2): the rows' roots (partials' sum, rstd, Sinkhorn; no matmul) may
    // sit on free cores of the device grid's column past max_grid (and on spare cores of max_grid), one row a core,
    // as many rows as there are such cores; the other rows keep their root on a unit core. Bit-identical.
    bool roots_beyond = false;
};

// The collapse option's call arguments (P.34): the next step's pre, its coefficient scalars, the caller's buffers.
struct MhcPostCollapseArgs {
    Tensor collapse_pre;
    std::array<double, 3> scale{};
    std::vector<double> base;
    double inv_nc = 0.0;
    double norm_eps = 1e-6;
    double hc_eps = 1e-6;
    uint32_t sinkhorn_iters = 20;
    std::optional<Tensor> hc_output;
    std::optional<Tensor> y_output;
    // P.35 (norm): the norm's weight (..., 1, C) fp32 TILE (None = off) and epsilon
    std::optional<Tensor> norm_weight;
    double rms_eps = 1e-6;
    // P.36 (feed): the head's input buffer (the column split over the axis), its two global semaphores, links, axis
    std::optional<Tensor> feed_output;
    std::vector<uint32_t> feed_semaphores;
    uint32_t feed_links = 1;
    uint32_t feed_axis = 1;
    // P.83 (fast): the pipelined program (MhcPostStatsParams::fast)
    bool fast = false;
    // PB.8 (v2): MhcPostStatsParams::v2
    bool v2 = false;
    // PM.1: MhcPostStatsParams::feed_beyond
    bool feed_beyond = false;
    // MP.2: MhcPostStatsParams::tail_v2 / roots_beyond
    bool tail_v2 = false;
    bool roots_beyond = false;
};

struct MhcPostStatsInputs {
    Tensor input;     // F   (..., T, C)      fp32, or bf16 (P.19: its own CB, define MHC_POST_STATS_F16)
    Tensor residual;  // X   (..., T, n*C)    fp32
    Tensor post;      // (..., T, n)          fp32
    Tensor comb;      // (..., T, n*n)        fp32
    Tensor weight;    // W   (..., n*C, 32)   fp32, leading dims 1
    // P.16 (default absent = the op allocates): the caller's X', stats and scratch buffers
    std::optional<Tensor> output;
    std::optional<Tensor> stats_output;
    std::optional<Tensor> stats_scratch;
    // P.34 (collapse): the pre y collapses with (fp32 (..., T, n..32), columns 0..n-1) and the caller's hc / y buffers
    std::optional<Tensor> collapse_pre;
    std::optional<Tensor> hc_output;
    std::optional<Tensor> y_output;
    // P.35 (norm): the norm's weight, (..., 1, C) fp32 TILE
    std::optional<Tensor> norm_weight;
    // P.36 (feed): the head's input (..., G T, C / G) in X's dtype, written on every chip of the group
    std::optional<Tensor> feed_output;
};

// The work plan (host): column blocks of `cols_per_block` tiles; a unit = one block of one token tile-row, units
// block-major (u = b * row_tiles + r) split contiguously over the grid. Each unit's partial row goes to a DRAM scratch
// page; the root core of each row sums its `blocks` partials in block order (see the program factory).
struct MhcPostStatsPlan {
    uint32_t n = 0, col_tiles = 0, row_tiles = 0, cols_per_block = 0, blocks = 0, units = 0;
};
MhcPostStatsPlan mhc_post_stats_plan(
    const MhcPostStatsInputs& in, const std::optional<tt::tt_metal::CoreCoord>& max_grid = std::nullopt);

struct MhcPostStatsProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MhcPostStatsParams& operation_attributes,
        const MhcPostStatsInputs& tensor_args,
        std::vector<Tensor>& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const MhcPostStatsParams& operation_attributes,
        const MhcPostStatsInputs& tensor_args,
        std::vector<Tensor>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

struct MhcPostStatsDeviceOperation {
    using operation_attributes_t = MhcPostStatsParams;
    using tensor_args_t = MhcPostStatsInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;  // [X', stats, scratch] (+ [hc, y] with collapse)
    using program_factory_t = std::variant<MhcPostStatsProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::bringup::ds41::mhc_post_ttnn

namespace ttnn::prim::bringup::ds41 {
std::vector<ttnn::Tensor> mhc_post_stats(
    const ttnn::Tensor& input,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& weight,
    const tt::tt_metal::ComputeConfigDescriptor& compute_config,
    bool comb_transposed,
    uint32_t post_col = 0,
    uint32_t comb_col = 0,
    const std::optional<ttnn::Tensor>& output_tensor = std::nullopt,
    const std::optional<ttnn::Tensor>& stats_output = std::nullopt,
    const std::optional<ttnn::Tensor>& stats_scratch = std::nullopt,
    std::optional<tt::tt_metal::CoreCoord> max_grid = std::nullopt,
    const std::optional<ttnn::operations::bringup::ds41::mhc_post_ttnn::MhcPostCollapseArgs>& collapse = std::nullopt);
}  // namespace ttnn::prim::bringup::ds41
