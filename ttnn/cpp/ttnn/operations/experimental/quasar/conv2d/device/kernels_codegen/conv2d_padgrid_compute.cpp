// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, split PADGRID: the product on a zero-padded output grid.
//
// The cluster's band (cb_band, an ALL ring filled by conv2d_padgrid_band_reader.cpp, which hands the band's head over
// ahead of the rest where it can) holds its input rows as the PADDED image: images stacked at hp x wp sticks,
// every padded position a zero stick, wp >= W + pl + pr. The output is computed on the padded grid h_out x wp an image
// (h_out * wp a multiple of 32, so no tile-row crosses an image): row r of padded tile-row P is padded output position
// q = 32 P + r - n * h_out * wp of image n, (i, j') = (q / wp, q % wp), and for every tap (a, b) its window stick is
// the padded input stick n * hp * wp + q + a * wp + b. So a tap's 32 rows are 32 CONSECUTIVE sticks of the band, the
// tap's offset a * wp + b sticks from the tile-row's base: window tile (P, a, b, c) is UNPACR_TILIZE straight from the
// band at stick (base(P) + a * wp + b), tile column c, row pitch one stick. No gather, no window ring, no zero written
// per window, no mask. Rows with j' >= W_out compute garbage that the writer never stores (conv2d_padgrid_writer.cpp
// compacts the real rows into the output).
//
// The output ring (CONV2D_PADGRID_TILE_PUSH, which the host always sets):
// cb_out_tiles is STRIDED, NEO t's entries its own column, and each tile is pushed as soon as it is packed (tile k of
// the unit is the k-th pack: pass s, tile-row i, channel d of the pass), so the writer starts its writes under the pack
// of the next tiles (and, with several passes, under the next pass's products). Without the define: the unit's block
// pushed once after its last pass.
//
// Everything else is the one-entry fused two-tile-row unit of the op (conv2d_compute.cpp, CONV2D_MB2_ONE): a unit is
// two padded tile-rows x N_b channel tiles x the whole K, in N_b / N_sub passes of 2 x N_sub accumulators in DEST,
// the snake product with walks A and B in turn, unit 0's first pass waiting for the WMC wave's shares as they land, the
// bias row broadcast into DEST, the ReLU by the packer. The helpers below are that file's, copied (the op's kernel
// cannot be included: it defines kernel_main); only the window's addresses differ.
//
// The product runs on the experimental compute API matmul_tilize_in0.h, as the op's fused unit: the unpacker tilizes
// the matmul's in0 straight from the band at any row (every unit addresses its own rows of the one resident band, nine
// taps at nine offsets), and each product releases only the source register the next one reloads.
// Regime STAIR (CONV2D_PADGRID_STAIR): a NEO's tiles are passes of the group's staircase path, dealt to the NEOs in
// turn, instead of the slots of its rounds (conv2d_padgrid_stair.hpp); the snake becomes the stair's walk
// (stair::math_alt / stair::unpack_alt). The walk of every pass is worked out once, into a table (stair::Pass), while
// the band is still on its way. Every pass (every unit of the slots) waits for the band as far as its own tile-rows
// read it, with unpack_wait_front_stream, so a NEO's first products do not wait for the band's last rows; a NEO's last
// pass waits for the whole band, which the pop at the kernel's end follows. The head-first wave's plans
// (CONV2D_PADGRID_ROWWAIT): unit 0's first pass waits for the weight slice K tile-row by K tile-row with
// unpack_wait_front_stream, which holds the unpacker's next instructions until the ring holds the row.
// DataflowBuffer::wait_front also blocks the thread until every unpack queued before it has run, which would empty the
// snake's queue of unpacks at every K tile-row of the pass; the stream wait leaves the thread queuing. Every such wait
// is followed by that row's unpacks before the ring is popped (the simulator refuses a pop that may pass a pending
// wait).
// Regime BLOCKS (CONV2D_PADGRID_BLOCKS, with STAIR's define; conv2d_padgrid_stair.hpp): the group's tile-rows are
// dealt in rounds of row groups, and a NEO's pass is one row group x its strip of two channel tiles, a block of up to
// four tile-rows x 2 accumulators. A block's products are a SWEEP (conv2d_sweep.hpp): the accumulators lie in DEST in
// the order a K tile's products take them, so nothing is written between two products; a tile-row's window tile
// serves its two products, the K tile's two weight tiles are loaded once into SrcA's two banks and handed back for
// the tile-rows that take them again, and both bias rows of the strip are in SrcB at once. The waits are STAIR's:
// every pass for the band as far as its tile-rows read it, the first pass for the weight slice K tile-row by K
// tile-row (a K tile's weights are asked for while the K tile before runs).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#ifdef CONV2D_PADGRID_ROW_PASS
#include "api/tensor/local_tensor_accessor.h"
#ifdef TRISC_PACK
#include "risc_common.h"
#endif
#endif
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/unpack_wait_stream.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_l1.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_padgrid_stair.hpp"
#ifdef CONV2D_PADGRID_BLOCKS
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_sweep.hpp"
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch (32x32 tiles).
constexpr uint32_t FACE_ROWS_A_TILE_ROW = 2;

// --- the op's one-entry fused unit's walks (conv2d_compute.cpp, CONV2D_MB2_ONE), copied: the 2 x n_b products of a
// K tile as a snake; accumulator (i, d) at DEST tile i * n_b + d. Walk A takes the window (SrcB) fresh after an even
// product and the weight (SrcA) after an odd one, walk B the other way round; both are fresh at the next K tile. ---
template <uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    constexpr uint32_t P = 2 * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        const MatmulRelease release = j + 1 == P                   ? MatmulRelease::Both
                                      : (((j & 1) == 0) == walk_a) ? MatmulRelease::In0
                                                                   : MatmulRelease::In1;
        mm_tilize_in0_math(i * n_b + d, release);
    }
}

// The unpacks of math_walk in its order: product 0 takes both operands, every later one the operand the one before
// released. win0 / win1: the two tile-rows' tiles of the K tile; w0: the weight tile of (k, channel 0).
template <uint32_t n_b, bool walk_a>
ALWI void unpack_walk(uint32_t win0, uint32_t win1, uint32_t w0, uint32_t s_wt) {
    constexpr uint32_t P = 2 * n_b;
    mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
    mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        if (((j & 1) == 1) == walk_a) {
            mm_tilize_in0_unpack_in0(dfb::cb_band, i ? win1 : win0);
        } else {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, w0 + d * s_wt);
        }
    }
}

// One K tile: walk A (walk = 0) or walk B. Walk B's channel index wraps, so an odd n_b takes walk A at every K tile.
// Each thread runs its own half (the other compiles to nothing) and counts the walks itself, in step.
template <uint32_t n_b>
ALWI void product_k(uint32_t walk, uint32_t win0, uint32_t win1, uint32_t w0, uint32_t s_wt) {
    if (n_b % 2 == 1 || walk == 0) {
        unpack_walk<n_b, true>(win0, win1, w0, s_wt);
        math_walk<n_b, true>();
    } else {
        unpack_walk<n_b, false>(win0, win1, w0, s_wt);
        math_walk<n_b, false>();
    }
}

// --- regime STAIR ---------------------------------------------------------------------------------------------------
// The M group's R padded tile-rows x N_b channel tiles are ONE path, cut into passes of L tiles (the host's stair_len,
// at most DEST's tiles; the path's last pass is what is left) that are dealt to the NEOs in turn: NEO t's pass u is the
// path's pass u * C + t (conv2d_padgrid_stair.hpp, the writer's definition too). A NEO's work is its passes' tiles x
// the whole K, where the slots give it rounds x 2 x N_b (ResNet-50 layer3's 3x3 on a batch of 16, 256 -> 256 channels
// at 14 x 14: 7 tiles against 8). Dealt in turn, the passes of one round lie side by side on the path. Two consecutive
// tiles of the path share a tile-row (the next weight tile is fresh: SrcA) or a channel tile (the next window tile is
// fresh: SrcB), the fresh side alternating (where two strips meet the tile-row stays: two moves in a row take a fresh
// weight). The products and the accumulators are the slots' (the bias, then K in order), so the output is the slots'
// bit for bit.

namespace stair {
// How a pass walks its tiles at every K tile: by its tables (math_k, unpack_k), or a pure pass's compile-time walk
// (math_alt, unpack_alt) started on a fresh weight, started on a fresh window, or reversed.
enum class Walk : uint32_t { Table, WeightFirst, WindowFirst, Reversed };

// A pass of at most L tiles as its loop reads it. col: accumulator j's channel tile (its bias). By the tables: win[j]
// and wt[j] are tile j's tile-row and channel tile, and bit j of the masks is product j (fresh_*: the operand it loads
// afresh; clr_*: the source registers it releases). A pure pass: win holds its window loads in the walk's order, wt[0]
// and wt[1] the two channel tiles its weight loads alternate between. Tile-rows are the first stick's offset in the
// band, in L1 rows one tile wide; the weight's channel tiles are scaled by its ring's stride. band: the band's entries
// from its front up to the last one the pass reads.
template <uint32_t L>
struct Pass {
    uint32_t win[L];
    uint32_t wt[L];
    uint32_t band;
    uint8_t col[L];
    uint8_t count;
    uint8_t fresh_wt, fresh_win, clr_ab, clr_b;
    Walk walk;
};

// The bytes the passes' table may take on a thread's stack: a budget of this kernel's. The table cannot be a global,
// which the cluster's NEOs would share.
constexpr uint32_t kPassTableBytes = 1024;

// A pure pass (see the kernel): L products whose fresh operand alternates, the weight first where start_wt, product j
// into DEST tile j (L - 1 - j for a pass walked from its end).
template <uint32_t L, bool start_wt, bool rev>
ALWI void math_alt() {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        const MatmulRelease release = j + 1 == L                           ? MatmulRelease::Both
                                      : ((((j + 1) & 1) == 1) == start_wt) ? MatmulRelease::In1  // a fresh weight next
                                                                           : MatmulRelease::In0;
        mm_tilize_in0_math(rev ? L - 1 - j : j, release);
    }
}

// Any other pass, by its tables: product j into DEST tile j, then the register(s) product j + 1 reloads released (bit j
// of clr_ab both, the last product or a jump; else of clr_b the window's, SrcB; else the weight's, SrcA).
template <uint32_t L>
ALWI void math_k(uint32_t count, uint32_t clr_ab, uint32_t clr_b) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        if (j < count) {
            const MatmulRelease release = ((clr_ab >> j) & 1)  ? MatmulRelease::Both
                                          : ((clr_b >> j) & 1) ? MatmulRelease::In0
                                                               : MatmulRelease::In1;
            mm_tilize_in0_math(j, release);
        }
    }
}

// A pure pass's K tile: the weight tiles alternate between two channel tiles (wt0 first), window load i is win[i], no
// branch on the pass's tables. (The same walk by the tables, one test a product, is slower: the unpack thread's
// instructions bound it, not the unpackers.)
template <uint32_t L, bool start_wt>
ALWI void unpack_alt(uint32_t wt0, uint32_t wt1, const uint32_t* win, uint32_t win_k) {
    mm_tilize_in0_unpack_in1(dfb::cb_weight, wt0);
    mm_tilize_in0_unpack_in0(dfb::cb_band, win_k + win[0]);
    uint32_t nw = 1, nv = 1;
#pragma GCC unroll 8
    for (uint32_t j = 1; j < L; ++j) {
        if (((j & 1) == 1) == start_wt) {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, (nv & 1) ? wt1 : wt0);
            ++nv;
        } else {
            mm_tilize_in0_unpack_in0(dfb::cb_band, win_k + win[nw]);
            ++nw;
        }
    }
}

// Any other pass's K tile, by its tables: for product j the weight tile if its channel tile is new, the window tile if
// its tile-row is.
template <uint32_t L>
ALWI void unpack_k(
    uint32_t count,
    uint32_t fresh_wt,
    uint32_t fresh_win,
    const uint32_t* wt,
    uint32_t wt_k,
    const uint32_t* win,
    uint32_t win_k) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        if (j < count) {
            if ((fresh_wt >> j) & 1) {
                mm_tilize_in0_unpack_in1(dfb::cb_weight, wt_k + wt[j]);
            }
            if ((fresh_win >> j) & 1) {
                mm_tilize_in0_unpack_in0(dfb::cb_band, win_k + win[j]);
            }
        }
    }
}
}  // namespace stair

#ifdef CONV2D_PADGRID_BLOCKS
namespace blocks {
// A pass of regime BLOCKS as its loop reads it. win: its tile-rows, each as its first stick's offset in the band, in
// L1 rows one tile wide. band: the band's entries from its front up to the last one the pass reads. rows: the
// tile-rows of its block, which its sweep computes and whose tiles it packs.
struct Pass {
    uint32_t win[conv2d_sweep::kMostRows];
    uint32_t band;
    uint8_t rows;
};
}  // namespace blocks
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t C_in_t = get_arg(args::in_c_tiles);
    constexpr uint32_t kernel_w = get_arg(args::kernel_w);
    constexpr uint32_t taps = get_arg(args::taps);
    constexpr uint32_t kernel_h = taps / kernel_w;
    static_assert(K_t == taps * C_in_t, "K tile k = tap (a * kW + b), tile column c: the prepared weight's rows");
    constexpr uint32_t wp = get_arg(args::row_pitch);         // sticks a padded row
    constexpr uint32_t img_out = get_arg(args::img_out);      // padded output positions an image (whole tiles)
    constexpr uint32_t img_skip = get_arg(args::img_skip);    // padded input sticks an image beyond img_out
    constexpr uint32_t m_pad_t = get_arg(args::m_pad_tiles);  // padded tile-rows of the call
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    static_assert(img_out % 32 == 0, "a padded tile-row never crosses an image");
    // A tile-row reads the band from its first stick to the last tap's last stick: tile_row_reach L1 rows one tile
    // wide from its offset on. An entry of the band (a tile's bytes) is BAND_ENTRY_ROWS of them.
    constexpr uint32_t tile_row_reach = ((kernel_h - 1) * wp + kernel_w - 1 + 32) * C_in_t;
    constexpr uint32_t BAND_ENTRY_ROWS = 32;
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t blk = M_b * N_sub;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's 2 x N_sub accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);  // a test hook: NEO t adds every product t + 1 times
    constexpr uint32_t T = K_t * N_b;

    const uint32_t num_rounds = get_arg(args::num_rounds);
    // The M group's first padded tile-row and its tile-rows: whole rounds, whole images in rounds with slots to
    // spare (the host's regime IMG), or in regime STAIR an even share of the grid's tile-rows.
    const uint32_t row_start = get_arg(args::row_start);
    constexpr uint32_t group_rows = get_arg(args::group_tile_rows);
    const uint32_t row_end = row_start + group_rows < m_pad_t ? row_start + group_rows : m_pad_t;
    const uint32_t band_lo = get_arg(args::band_lo);  // the band's first padded stick
#ifndef CONV2D_PADGRID_ROWWAIT
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares; 1 on a plan without the wave
#endif
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    uint32_t walk = 0;  // the next K tile's walk (the slots' snake): A and B in turn

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight, dfb::cb_out_tiles);
#ifdef CONV2D_PADGRID_ROW_PASS
    // --- the row pass: the input came in tile layout (the host's Geometry::in_untilize). Before anything reads the
    // cluster's shard of it, NEO t untilizes the shard's tile-rows t, t + C, .. IN PLACE, row_pass_section_tiles tiles
    // a DEST section: the math thread lends the section to the unpacker, which unpacks the tile-rows' tiles straight
    // into it; the loan's return waits for those writes; the packer then packs each tile-row untilized over the bytes
    // its tiles came from (a tile-row's tiles and its 32 sticks are the same bytes of the shard). The next section is
    // unpacked into the other half of DEST under the packs. No dataflow buffer takes part: both descriptors are
    // programmed on the shard by its address in L1.
    // Then the NEO says so: its word of the cluster's ready block (the entry behind the band in cb_band's ring, which
    // the band reader's hart reaches too) takes the launch's nonce. The PACK thread stores it, behind its own sync
    // and the packer's idle: everything it issued has run, and the packer has written the NEO's last tile-row. (The
    // block's address comes from the unpack thread, the one of the three that knows cb_band.)
    // The band readers (conv2d_padgrid_band_reader.cpp) hand nothing of this shard on before the CLUSTER's word holds
    // the nonce: the first word of the block, which every NEO's pack thread stores once it has seen all four NEOs'
    // words (bytes 16 to 31) hold it.
    // The product's set-up below writes configuration, which waits for the unpacks and packs queued here: it comes
    // behind the passes' table, so that the math and unpack threads work their tables out under the pass. ---
    {
        constexpr uint32_t section_tiles = get_arg(args::row_pass_section_tiles);
        static_assert(C_in_t <= section_tiles, "a tile-row of the input is whole in one DEST section");
        static_assert(section_tiles <= compute_kernel_lib::DEST_AUTO_LIMIT, "a section is half of DEST at most");
        static_assert(!DST_ACCUM_MODE, "the pass moves 16-bit tiles through a 16-bit DEST");
        constexpr uint32_t batch = section_tiles / C_in_t;                   // tile-rows a section
        const uint32_t shard_tile_rows = get_arg(args::row_pass_tile_rows);  // of this cluster's shard; 0: no shard
#ifdef TRISC_UNPACK
        ckernel::mailbox_write(
            ckernel::ThreadId::PackThreadId,
            (get_local_dfb_interface(get_operand_id(dfb::cb_band)).tc_slots[0].base_addr << 4) +
                band_entries * 32 * 32 * sizeof(uint16_t));
#endif
        // LLK direct, missing: unpack and pack on an L1 region that is no dataflow buffer (here a tensor's shard).
        UNPACK((ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::DEFAULT_TENSOR_SHAPE,
            static_cast<uint32_t>(
                local_mem::detail::AddressAccess::address(LocalTensorAccessor<uint32_t>(tensor::input).local_mem())) >>
                4,
            static_cast<uint32_t>(unpack_src_format[get_operand_id(dfb::cb_weight)]))));
        // LLK direct, missing: an unpack straight to DEST in a kernel whose other unpacks go to SrcA / SrcB (the
        // compute API lends DEST to the unpacker only where the whole kernel unpacks to DEST).
        UNPACK((_llk_unpack_dest_init_()));
        UNPACK((_llk_unpack_unary_operand_to_dest_init_(ckernel::trisc::BFD_ID_UNP0)));
        // LLK direct, missing: an untilizing pack into the tensor's shard, over the tiles just unpacked (in place).
        pack_untilize_dest_init<C_in_t, C_in_t>(dfb::cb_out_tiles);
        PACK((ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::DEFAULT_TENSOR_SHAPE,
            static_cast<uint32_t>(
                local_mem::detail::AddressAccess::address(LocalTensorAccessor<uint32_t>(tensor::input).local_mem())) >>
                4,
            static_cast<uint32_t>(pack_dst_format[get_output_id(dfb::cb_out_tiles)]))));
        for (uint32_t y0 = neo; y0 < shard_tile_rows; y0 += C * batch) {
            MATH((llk_math_wait_for_dest_available()));
            _llk_tile_regs_borrow_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t y = y0 + b * C;
                if (y < shard_tile_rows) {
                    for (uint32_t c = 0; c < C_in_t; ++c) {
                        UNPACK((_llk_unpack_unary_operand_to_dest_tile_(y * C_in_t + c, b * C_in_t + c)));
                    }
                }
            }
            _llk_tile_regs_return_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
            MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
            PACK((llk_packer_wait_for_math_done()));
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t y = y0 + b * C;
                if (y < shard_tile_rows) {
                    // the tile-row's first stick, in rows one tile wide from the shard's start
                    PACK((_llk_pack_untilize_(b * C_in_t, y * 32 * C_in_t, ckernel::DEFAULT_TENSOR_SHAPE)));
                }
            }
            PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
        }
#ifdef TRISC_PACK
        {
            conv2d_l1::wait_packed();
            const uint32_t ready_at = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
            volatile uint32_t* const ready = reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(ready_at));
            const uint32_t nonce = get_arg(args::row_pass_nonce);
            ready[C + neo] = nonce;
            // The cluster's word, once every NEO's word holds the nonce (each NEO stores it: the same value). The
            // other NEOs' pack threads store those words: every load of one follows a fence (conv2d_l1::wait_word).
            for (uint32_t t = 0; t < C; ++t) {
                conv2d_l1::wait_word(ready_at + (C + t) * sizeof(uint32_t), nonce);
            }
            ready[0] = nonce;
        }
#endif
    }
#endif
    auto product_setup = [&]() __attribute__((always_inline)) {
        if constexpr (activation == ACT_RELU) {
            pack_relu_config(
                ReluConfig::zero());  // the ReLU by the packer: every pack of this kernel is an output tile
        }
        // The product is set up once for the kernel, on the unpackers' formats of the startup above: nothing between
        // two passes changes it (the bias broadcast runs under it). The row pitch is one stick of the band (C_in_t
        // tiles wide).
        mm_tilize_in0_init(dfb::cb_band, dfb::cb_weight, C_in_t * FACE_ROWS_A_TILE_ROW);
#ifdef CONV2D_PADGRID_BLOCKS
        // The bias rows' buffer on its own descriptor, as mm_tilize_in0_bcast_row_init gives it one, and the sweep's
        // set-up on the math thread: the modifier that closes a block's last product, and the two rows' copies.
        // LLK direct, missing: mm_tilize_in0_bcast_row_init for a broadcast of two rows from one load into Dest
        // tiles that follow one another, and an init of products that follow one another (conv2d_sweep.hpp).
        UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_init(dfb::cb_bias)));
        MATH((_llk_math_matmul_reuse_block_init_<DST_ACCUM_MODE>()));
        MATH((_llk_math_matmul_reuse_bcast_rows_init_<DST_ACCUM_MODE>()));
#elif defined(CONV2D_HAS_BIAS)
        mm_tilize_in0_bcast_row_init(dfb::cb_band, dfb::cb_weight, dfb::cb_bias);
#endif
        // The packer is set up once too: every pack of the kernel is a tile of cb_out_tiles.
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
    };
#ifndef CONV2D_PADGRID_ROW_PASS
    product_setup();
#endif

    // Padded tile-row p's first padded input stick. Its image is found by steps from the image of the tile-row asked
    // for before it (a NEO's tile-rows follow one another closely), not by a division, which costs a thread more.
    uint32_t image = 0;
    auto first_stick = [&](uint32_t p) __attribute__((always_inline)) -> uint32_t {
        const uint32_t at = p * 32;
        while (at >= (image + 1) * img_out) {
            ++image;
        }
        while (at < image * img_out) {
            --image;
        }
        return at + image * img_skip;
    };

#if defined(CONV2D_PADGRID_BLOCKS)
    // Regime BLOCKS (conv2d_padgrid_stair.hpp): NEO `neo`'s pass of round u is a row group's tile-rows x its strip of
    // two channel tiles, num_rounds passes on every NEO of the cluster. L: the tiles of the tallest block, which is
    // what a pass moves the NEO's column of cb_out_tiles by.
#ifndef CONV2D_HAS_BIAS
#error "regime BLOCKS starts its accumulators from the bias rows"
#endif
    constexpr uint32_t L = get_arg(args::stair_len);
    constexpr uint32_t block_rows = get_arg(args::block_rows);            // a row group's tile-rows, and
    constexpr uint32_t block_late_rows = get_arg(args::block_late_rows);  // from round block_late_round on
    constexpr uint32_t block_late_round = get_arg(args::block_late_round);
    constexpr uint32_t strips = N_b / conv2d_sweep::kCols;
    static_assert(N_b % conv2d_sweep::kCols == 0 && C % strips == 0, "the strips of two channel tiles divide the NEOs");
    static_assert(
        block_late_rows >= 1 && block_late_rows <= block_rows && block_rows <= conv2d_sweep::kMostRows &&
            L == block_rows * conv2d_sweep::kCols,
        "a block is a sweep's accumulators, the tallest one the pass's block of the output ring");
    static_assert(!DST_ACCUM_MODE, "the sweep runs on a 16-bit accumulator");
    static_assert(tag_threads == 0, "the test hook that repeats a NEO's products is not in the sweep");
    constexpr uint32_t max_passes = get_arg(args::stair_passes);
    constexpr uint32_t pass_cap = get_arg(args::stair_max_passes);
    static_assert(max_passes >= 1 && max_passes <= pass_cap, "the plan's passes must be within the host's cap");
    const uint32_t rows = row_end - row_start;
    const uint32_t strip = neo % strips;
    // Every pass's tile-rows, worked out here, while the band's head and the weights are on their way.
    blocks::Pass passes[max_passes];
    for (uint32_t u = 0; u < num_rounds; ++u) {
        blocks::Pass& pass = passes[u];
        conv2d_padgrid::Block block =
            conv2d_padgrid::block_of(u, C, neo, strips, block_rows, block_late_rows, block_late_round, rows);
        if (block.rows == 0) {
            // No tile-row left for the NEO in this round: it computes the group's last one again and packs it, so
            // that every pass of the cluster runs the same course; the writer stores nothing of such a pass.
            block.row = rows - 1;
            block.rows = 1;
        }
        pass.rows = block.rows;
        uint32_t last_off = 0;
        for (uint32_t i = 0; i < conv2d_sweep::kMostRows; ++i) {
            // (a block's tile-rows follow one another, so the last one reaches furthest into the band)
            last_off = (first_stick(row_start + block.row + (i < block.rows ? i : block.rows - 1)) - band_lo) * C_in_t;
            pass.win[i] = last_off;
        }
        const uint32_t reads_to = (last_off + tile_row_reach + BAND_ENTRY_ROWS - 1) / BAND_ENTRY_ROWS;
        pass.band = u + 1 == num_rounds || reads_to > band_entries ? band_entries : reads_to;
    }
#elif defined(CONV2D_PADGRID_STAIR)
    // Regime STAIR (conv2d_padgrid_stair.hpp): the group's path in passes of L tiles, NEO `neo`'s pass u the path's
    // pass u * C + neo
    // (num_rounds passes, the same on every NEO: a pass past the path's end recomputes the path's last tile and the
    // writer stores nothing of it).
    constexpr uint32_t L = get_arg(args::stair_len);
    static_assert(L >= 1 && L <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's accumulators must fit DEST");
    static_assert(L <= 8, "a pass's products are the bits of its eight-bit masks");
    static_assert(N_b <= UINT8_MAX, "a channel tile must fit the pass table's eight-bit column");
    // The most passes a NEO of this plan runs (the host gives no cluster more: num_rounds <= stair_passes), and of
    // any plan (the host's kPadgridStairMaxPasses): the passes' table below is sized by the first and fits the
    // thread's stack up to the second.
    constexpr uint32_t max_passes = get_arg(args::stair_passes);
    constexpr uint32_t pass_cap = get_arg(args::stair_max_passes);
    static_assert(max_passes >= 1 && max_passes <= pass_cap, "the plan's passes must be within the host's cap");
    static_assert(
        pass_cap * sizeof(stair::Pass<L>) <= stair::kPassTableBytes,
        "the passes' table must stay within its budget of the thread's stack");
    const uint32_t rows = row_end - row_start;
    const uint32_t tiles = rows * N_b;
    // Every pass's walk, worked out here, while the band's head and the weights are on their way: between two passes
    // a thread then only reads its table, so the next pass's bias broadcast is not held up by that arithmetic.
    stair::Pass<L> passes[max_passes];
    for (uint32_t u = 0; u < num_rounds; ++u) {
        stair::Pass<L>& pass = passes[u];
        const conv2d_padgrid::StairPass dealt = conv2d_padgrid::stair_pass(u, C, neo, L, tiles);
        uint32_t q0 = dealt.first;
        uint32_t count = dealt.count;
        if (count == 0) {  // a pass past the path's end: recompute the path's last tile (never stored)
            count = 1;
            q0 = tiles - 1;
        }
        // The pass's tiles: tile-row (as its first stick's offset in the band, in L1 rows one tile wide) and channel
        // tile; which operand each product loads afresh; which source register each product releases.
        uint32_t row_off[L], col[L];
        uint32_t last_off = 0;  // the pass's last tile-row of the band
        uint32_t fresh_wt = 0, fresh_win = 0, clr_ab = 0, clr_b = 0;
        {
            uint32_t pr = ~0u, pc = ~0u;
            for (uint32_t j = 0; j < count; ++j) {
                uint32_t r, c;
                conv2d_padgrid::stair_tile(q0 + j, rows, N_b, r, c);
                row_off[j] = (first_stick(row_start + r) - band_lo) * C_in_t;
                last_off = row_off[j] > last_off ? row_off[j] : last_off;
                col[j] = c;
                fresh_wt |= (c != pc ? 1u : 0u) << j;
                fresh_win |= (r != pr ? 1u : 0u) << j;
                pr = r;
                pc = c;
            }
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t nwt = j + 1 < count ? (fresh_wt >> (j + 1)) & 1 : 1;
                const uint32_t nwin = j + 1 < count ? (fresh_win >> (j + 1)) & 1 : 1;
                clr_ab |= (nwt & nwin) << j;
                clr_b |= nwin << j;
            }
        }
        // A pure pass: L products, the fresh operand alternating from product 1 on, the weight tiles alternating
        // between two channel tiles. It runs the compile-time walks (math_alt, unpack_alt); any other pass (a short
        // last one, a strip one tile wide, two strips meeting) the table walks (math_k, unpack_k).
        constexpr uint32_t alt_odd = 0xAAAAAAAAu & ((1u << L) - 1u);   // products 1, 3, 5, ...
        constexpr uint32_t alt_even = 0x55555554u & ((1u << L) - 1u);  // products 2, 4, 6, ...
        const bool start_wt = (fresh_wt & alt_odd) == alt_odd;
        bool pure = count == L && L > 1 &&
                    ((fresh_wt == (1u | alt_odd) && fresh_win == (1u | alt_even)) ||
                     (fresh_wt == (1u | alt_even) && fresh_win == (1u | alt_odd)));
        uint32_t n_win = 0, n_wt = 0, win_tab[L] = {}, wt_col0 = col[0], wt_col1 = col[0];
        if (pure) {  // the window loads in order; the two channel tiles the weight loads alternate between
            for (uint32_t j = 0; j < count; ++j) {
                if ((fresh_win >> j) & 1) {
                    win_tab[n_win++] = row_off[j];
                }
                if ((fresh_wt >> j) & 1) {
                    if (n_wt == 1) {
                        wt_col1 = col[j];
                    } else if (col[j] != ((n_wt & 1) ? wt_col1 : wt_col0)) {
                        pure = false;  // a third channel tile (where two strips meet)
                    }
                    ++n_wt;
                }
            }
        }
        // The walk's direction: an odd pass is walked, every K tile, from the end whose first move takes a fresh
        // WEIGHT. Its two weight loads in a row then follow the both-fresh first product and the window side's two
        // loads in a row come before the K boundary; started on the window side, the tilize unpacker takes two loads
        // right after the both-fresh product, which is slower. The direction is the same on every K tile and on every
        // NEO: walked in reverse on alternate K tiles, both ends meet on one kind (three loads in a row on one
        // unpacker), the slowest order. An even pass starts and ends on one kind.
        const bool rev = pure && (L & 1) && !start_wt;
        if (rev) {  // the tables in the reversed walk's order: its windows last first, its weights from the last one
            for (uint32_t i = 0; i < n_win / 2; ++i) {
                const uint32_t t = win_tab[i];
                win_tab[i] = win_tab[n_win - 1 - i];
                win_tab[n_win - 1 - i] = t;
            }
            if (((n_wt - 1) & 1) != 0) {
                const uint32_t t = wt_col0;
                wt_col0 = wt_col1;
                wt_col1 = t;
            }
        }
        // The pass as its loop reads it: the weight's channel tiles scaled by its ring's stride (the bias takes them
        // unscaled), and the band as far as the pass reads it (the whole band for the NEO's last pass).
        const uint32_t reads_to = (last_off + tile_row_reach + BAND_ENTRY_ROWS - 1) / BAND_ENTRY_ROWS;
        pass.band = u + 1 == num_rounds || reads_to > band_entries ? band_entries : reads_to;
        pass.count = count;
        pass.walk = !pure      ? stair::Walk::Table
                    : rev      ? stair::Walk::Reversed
                    : start_wt ? stair::Walk::WeightFirst
                               : stair::Walk::WindowFirst;
        pass.fresh_wt = fresh_wt;
        pass.fresh_win = fresh_win;
        pass.clr_ab = clr_ab;
        pass.clr_b = clr_b;
        for (uint32_t j = 0; j < L; ++j) {
            pass.col[j] = j < count ? col[j] : 0;
            pass.win[j] = pure ? win_tab[j] : (j < count ? row_off[j] : 0);
            pass.wt[j] = j < count ? col[j] * s_wt : 0;
        }
        if constexpr (L > 1) {
            if (pure) {
                pass.wt[0] = wt_col0 * s_wt;
                pass.wt[1] = wt_col1 * s_wt;
            }
        }
    }
#endif
#ifdef CONV2D_PADGRID_ROW_PASS
    product_setup();
#endif

#ifndef CONV2D_PADGRID_ROWWAIT
    uint32_t q = 0, landed = 0;
#endif
#if defined(CONV2D_PADGRID_BLOCKS)
    // The band and the weight slice are popped once, at the kernel's end: their fronts are the same for every pass.
    [[maybe_unused]] const uint32_t front = mm_tilize_in0_front_row(dfb::cb_band);  // the band's stick 0
    // The NEO's strip in the weight slice: K tile k's two tiles of it.
    [[maybe_unused]] const uint32_t weight_front =
        mm_tilize_in0_in1_front(dfb::cb_weight) + strip * conv2d_sweep::kCols * s_wt;
    // K tile k = tap (a, b), tile column c: its window tile of a tile-row starts tap_rows[a * kernel_w + b] + c L1
    // rows one tile wide after the tile-row's first stick.
    [[maybe_unused]] uint32_t tap_rows[taps];
    for (uint32_t a = 0; a < kernel_h; ++a) {
        for (uint32_t b = 0; b < kernel_w; ++b) {
            tap_rows[a * kernel_w + b] = (a * wp + b) * C_in_t;
        }
    }
    for (uint32_t u = 0; u < num_rounds; ++u) {
        if (u == 0) {
            bias.wait_front(N_b);
        }
        const blocks::Pass& pass = passes[u];
        out.reserve_back(L);  // the pass's block of cb_out_tiles
        tile_regs_acquire();
        // The bias rows of the strip's two channel tiles in one load of SrcB, the first channel tile's in row 0: the
        // sweep's math half copies each down the 32 rows of its accumulators, an exact copy onto which the products
        // add. The window's unpacker reads the bias in between, and the product's set-up stays as it is.
        // LLK direct, missing: mm_tilize_in0_bcast_row for two rows of two tiles in one load.
        UNPACK((llk_unpack_matmul_tilize_in0_load_bcast_rows(
            dfb::cb_bias, strip * conv2d_sweep::kCols, strip * conv2d_sweep::kCols + 1)));
        mm_tilize_in0_bcast_row_end(dfb::cb_band);
        // The pass's rows of the band: the unpacker's instruction stream waits for them (this thread reads nothing of
        // the band itself), so the bias rows are loaded while they land.
        unpack_wait_front_stream(dfb::cb_band, pass.band);
#ifdef TRISC_UNPACK
        {
            // The first pass follows the wave: K tile-row k's N_b weight tiles before K tile k's two are loaded.
            const auto await_weights = [&]([[maybe_unused]] uint32_t k) __attribute__((always_inline)) {
#ifdef CONV2D_PADGRID_ROWWAIT
                if (u == 0) {
                    unpack_wait_front_stream(dfb::cb_weight, (k + 1) * N_b);
                }
#else
                if (u == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight.wait_front(landed);
                }
#endif
            };
            const auto load_weight = [&](uint32_t k, uint32_t d) __attribute__((always_inline)) {
                mm_tilize_in0_unpack_in1(dfb::cb_weight, weight_front + (k * N_b + d) * s_wt);
            };
            // The weight slice lies in its ring until the kernel's end: the hand-back of a weight's bank unpacks the
            // tile's first row again.
            // LLK direct, missing: mm_tilize_in0_keep_in1, in1's register handed back with the tile it holds.
            const auto keep_weight = [&](uint32_t k, uint32_t d) __attribute__((always_inline)) {
                llk_unpack_matmul_tilize_in0_rewrite_in1(dfb::cb_weight, weight_front + (k * N_b + d) * s_wt);
            };
            const auto band_there = []([[maybe_unused]] uint32_t k) __attribute__((always_inline)) {};
            const auto load_window = [&](uint32_t k, uint32_t i) __attribute__((always_inline)) {
                mm_tilize_in0_unpack_in0(dfb::cb_band, front + tap_rows[k / C_in_t] + k % C_in_t + pass.win[i]);
            };
            conv2d_sweep::loads<block_rows>(
                pass.rows, K_t, await_weights, load_weight, keep_weight, band_there, load_window);
        }
#endif
#ifdef TRISC_MATH
        // LLK direct, missing: mm_tilize_in0_math for a product at the Dest tile the one before it left the address
        // at, and mm_tilize_in0_bcast_row for the rows of one load (conv2d_sweep.hpp).
        conv2d_sweep::pass<block_rows>(
            pass.rows, K_t, static_cast<DataFormat>(unpack_dst_format[static_cast<uint32_t>(dfb::cb_weight)]));
#endif
        tile_regs_commit();
        tile_regs_wait();
        // Tile j of the block (its tile-row j / 2, the strip's channel tile j mod 2) is the next entry of this NEO's
        // column; its accumulator lies where the sweep's products take it.
        const uint32_t tiles = pass.rows * conv2d_sweep::kCols;
        for (uint32_t j = 0; j < tiles; ++j) {
            pack_tile<true>(
                conv2d_sweep::dest_tile(j / conv2d_sweep::kCols, j % conv2d_sweep::kCols), dfb::cb_out_tiles, 0);
            out.push_back(1);
        }
        tile_regs_release();
        if (tiles < L) {
            out.push_back(L - tiles);  // a shorter block's unused entries: every pass moves the column by L
        }
    }
#elif defined(CONV2D_PADGRID_STAIR)
    // The band and the weight slice are popped once, at the kernel's end: their fronts are the same for every pass.
    const uint32_t front = mm_tilize_in0_front_row(dfb::cb_band);  // the band's stick 0
    const uint32_t weight_front = mm_tilize_in0_in1_front(dfb::cb_weight);
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        const stair::Pass<L>& pass = passes[u];
        const uint32_t count = pass.count;
        out.reserve_back(L);  // the pass's block of cb_out_tiles
        tile_regs_acquire();
#if defined(CONV2D_HAS_BIAS)
        // The bias row broadcast down the 32 rows of every accumulator, its own channel tile's: an exact copy, onto
        // which the product adds. The accumulators that follow one another on a channel tile (up to where the path
        // takes a fresh weight) share one load of its bias, and the product's set-up stays as it is: the window's
        // unpacker reads the bias in between.
        mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
        for (uint32_t j = 0; j < count;) {
            uint32_t run = 1;
            while (j + run < count && ((pass.fresh_wt >> (j + run)) & 1) == 0) {
                ++run;
            }
            mm_tilize_in0_bcast_row(dfb::cb_bias, pass.col[j], j, 1, run);
            j += run;
        }
        mm_tilize_in0_bcast_row_end(dfb::cb_band);
#endif
        // The pass's rows of the band: the unpacker's instruction stream waits for them (this thread reads nothing of
        // the band itself), so the bias above is broadcast while they land.
        unpack_wait_front_stream(dfb::cb_band, pass.band);
        uint32_t k = 0;
        for (uint32_t a = 0; a < kernel_h; ++a) {
            for (uint32_t b = 0; b < kernel_w; ++b) {
                const uint32_t tap_rows = (a * wp + b) * C_in_t;
                for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef CONV2D_PADGRID_ROWWAIT
                    if (u == 0) {  // the first pass follows the head-first wave, K tile-row by K tile-row
                        unpack_wait_front_stream(dfb::cb_weight, (k + 1) * N_b);
                    }
#else
                    if (u == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                        while ((q + 1) * T / S < (k + 1) * N_b) {
                            ++q;
                        }
                        landed = (q + 1) * T / S;
                        weight.wait_front(landed);
                    }
#endif
                    // The unpack thread's loads, then the math thread's products: each thread runs its own loop (the
                    // other's compiles to nothing).
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        const uint32_t wt_k = weight_front + k * N_b * s_wt;
                        const uint32_t win_k = front + tap_rows + c;
                        if constexpr (L > 1) {
                            if (pass.walk != stair::Walk::Table) {
                                if (pass.walk == stair::Walk::WindowFirst) {
                                    stair::unpack_alt<L, false>(wt_k + pass.wt[0], wt_k + pass.wt[1], pass.win, win_k);
                                } else {
                                    stair::unpack_alt<L, true>(wt_k + pass.wt[0], wt_k + pass.wt[1], pass.win, win_k);
                                }
                                continue;
                            }
                        }
                        stair::unpack_k<L>(count, pass.fresh_wt, pass.fresh_win, pass.wt, wt_k, pass.win, win_k);
                    }
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        if constexpr (L > 1) {
                            if (pass.walk != stair::Walk::Table) {
                                if (pass.walk == stair::Walk::Reversed) {
                                    stair::math_alt<L, true, true>();
                                } else if (pass.walk == stair::Walk::WeightFirst) {
                                    stair::math_alt<L, true, false>();
                                } else {
                                    stair::math_alt<L, false, false>();
                                }
                                continue;
                            }
                        }
                        stair::math_k<L>(count, pass.clr_ab, pass.clr_b);
                    }
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < count; ++j) {
#ifdef CONV2D_PADGRID_TILE_PUSH
            pack_tile<true>(
                j, dfb::cb_out_tiles, 0);  // DEST tile j = path position j: the next entry of this NEO's column
            out.push_back(1);
#else
            pack_tile<true>(j, dfb::cb_out_tiles, j);
#endif
        }
        tile_regs_release();
#ifdef CONV2D_PADGRID_TILE_PUSH
        if (count < L) {
            out.push_back(L - count);  // a short pass's unused entries: every pass moves the column by L
        }
#else
        out.push_back(L);
#endif
    }
#else
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        // The unit's two padded tile-rows (a slot past the last recomputes the last one: the writer skips it), each
        // as its first stick's offset in the band, in L1 rows one tile wide (C_in_t a stick).
        uint32_t base_rows[M_b];
        for (uint32_t i = 0; i < M_b; ++i) {
            uint32_t p = row_start + (u * C + neo) * M_b + i;  // a slot past the group's last recomputes its last
            if (p >= row_end) {
                p = row_end - 1;
            }
            base_rows[i] = (first_stick(p) - band_lo) * C_in_t;
        }
        // The band as far as the unit reads it (its second tile-row is the later one); the whole band for the NEO's
        // last unit.
        const uint32_t reads_to = (base_rows[M_b - 1] + tile_row_reach + BAND_ENTRY_ROWS - 1) / BAND_ENTRY_ROWS;
        const uint32_t unit_band = u + 1 == num_rounds || reads_to > band_entries ? band_entries : reads_to;
        out.reserve_back(M_b * N_b);  // the unit's tiles of cb_out_tiles
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = s * N_sub;
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
            // A channel tile's bias is loaded once for the accumulators of both tile-rows, and the product's set-up
            // stays as it is: the window's unpacker reads the bias in between.
            mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                mm_tilize_in0_bcast_row(dfb::cb_bias, col0 + d, d, N_sub, M_b);
            }
            mm_tilize_in0_bcast_row_end(dfb::cb_band);
#endif
            // The unit's rows of the band: the unpacker's instruction stream waits for them (this thread reads nothing
            // of the band itself), so the bias above is broadcast while they land.
            unpack_wait_front_stream(dfb::cb_band, unit_band);
            // Where the pass's operands lie, taken once a pass: the unit's two tile-rows in the band (in L1 rows one
            // tile wide) and the weight at the pass's first channel tile.
            const uint32_t front = mm_tilize_in0_front_row(dfb::cb_band);  // the band's stick 0
            const uint32_t win0 = front + base_rows[0];
            const uint32_t win1 = front + base_rows[1];
            const uint32_t w0 = mm_tilize_in0_in1_front(dfb::cb_weight) + col0 * s_wt;
            uint32_t k = 0;
            for (uint32_t a = 0; a < kernel_h; ++a) {
                for (uint32_t b = 0; b < kernel_w; ++b) {
                    // tap (a, b): its 32 rows start a * wp + b sticks after the tile-row's base
                    const uint32_t tap_rows = (a * wp + b) * C_in_t;
                    for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef CONV2D_PADGRID_ROWWAIT
                        // The head-first wave's plans (padgrid_head_wave, conv2d_codegen_padgrid.cpp; every other plan
                        // compiles the wait_front of the #else below). Unit 0's first pass follows the wave: K
                        // tile-row k's N_b weight tiles are waited for by the unpacker's instruction stream alone
                        // (this thread reads nothing of the ring itself, so it does not block), whatever the wave's
                        // shares are. Not weight.wait_front: that also blocks the thread until the wait has
                        // resolved, i.e. until every unpack queued before it has run, which is slower whether it is
                        // called once a K tile-row or once a share.
                        if (u == 0 && s == 0) {
                            unpack_wait_front_stream(dfb::cb_weight, (k + 1) * N_b);
                        }
#else
                        if (u == 0 && s == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                            while ((q + 1) * T / S < (k + 1) * N_b) {
                                ++q;
                            }
                            landed = (q + 1) * T / S;
                            weight.wait_front(landed);
                        }
#endif
                        for (uint32_t rp = 0; rp < reps; ++rp) {
                            product_k<N_sub>(walk, win0 + tap_rows + c, win1 + tap_rows + c, w0 + k * N_b * s_wt, s_wt);
                            walk ^= 1;
                        }
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
#ifdef CONV2D_PADGRID_TILE_PUSH
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, 0);  // the next entry of this NEO's column
                    out.push_back(1);
#else
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_b + col0 + d);
#endif
                }
            }
            tile_regs_release();
        }
#ifndef CONV2D_PADGRID_TILE_PUSH
        out.push_back(M_b * N_b);
#endif
    }
#endif                      // CONV2D_PADGRID_STAIR
    if (num_rounds == 0) {  // a cluster with no rounds (none on a plan the host builds) still frees what it holds
        band.wait_front(band_entries);
        weight.wait_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
#ifdef CONV2D_HAS_BIAS
        dummy_unpack(dfb::cb_bias);
#endif
        dummy_unpack(dfb::cb_band);
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    bias.pop_front(N_b);
#endif
    band.pop_front(band_entries);
}
