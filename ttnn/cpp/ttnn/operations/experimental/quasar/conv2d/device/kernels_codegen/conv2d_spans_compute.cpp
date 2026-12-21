// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime SPANS in place (conv2d_spans.hpp has the call, the store and the positions): the engines
// of a core.
//
// A core computes the `rows` tile-rows of its own output shard. NEO t takes tile-rows [t q, (t + 1) q) of them, q =
// neo_rows, in PASSES of up to four tile-rows x the output's two channel tiles: eight accumulators at most, half of a
// double-buffered DEST. A pass starts every accumulator from its channel tile's bias row, sums the window's K tiles in
// ascending order in one sweep, and packs its tiles (with the ReLU, by the packer) into their places in the output's
// shard while the next pass fills the other half of DEST. A NEO's last pass holds the tile-rows the full ones leave.
//
// THE WINDOW. K tile k = (window row a, tile column j of it); tile row q of it is the 32 values from stick q + 2 j of
// window row a's span on. A tile-row whose 32 positions lie in one output row: one tilize at the stick's pitch from
// the span's first stick, where it lies in the input (its position, conv2d_spans.hpp). A CROSSING tile-row (16
// positions at an output row's end, 16 at the next one's start): the same tilize without the data-valid, which gives
// the first 16 tile rows, then the tile's two lower faces from the second half's span, 16 sticks each: at the stick's
// pitch a face of the tile is 16 consecutive sticks of the input. An input row is read from the core's own shard, or,
// a seam row, from where the core's hart staged it: the unpacker's second descriptor, at the same position.
//
// THE SWEEP (conv2d_sweep.hpp). The accumulators lie in DEST in the order a K tile's products take them, so a
// product's own closing instruction moves the Dest address on and releases what the next product replaces: nothing is
// written between two products. A tile-row's window tile serves its two products; a K tile's two weight tiles are
// loaded once into SrcA's two banks and handed back for the tile-rows that take them again; both bias rows are in
// SrcB at once.
//
// LLK direct, each for the lack of a compute-API call:
//   - the formats and buffer descriptors of the unpackers and the packer, the product's set-up, the bias broadcast,
//     the weight's load, the packs: the compute API's calls for them (compute_kernel_hw_startup, mm_tilize_in0_init,
//     mm_tilize_in0_bcast_row*, mm_tilize_in0_unpack_in1, pack_init, pack_tile) take dataflow buffers, and this
//     program has none: its operands are regions of L1;
//   - the window's load: mm_tilize_in0_unpack_in0 takes a dataflow buffer and a position in rows of 32 values from its
//     front. Missing: a load that takes a buffer descriptor and a position in sticks (a row of an odd number of
//     sticks starts every second row on an odd one), without a write of the offset register a load: here the
//     position goes into the unpacker's source face counter, which counts sticks with a Z stride of one face row,
//     from an offset written once a pass;
//   - the crossing tile-row's load: no compute-API call loads a tile's halves from two places.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_spans.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_sweep.hpp"
#ifdef TRISC_UNPACK
#include "ckernel_buf_desc.h"
#include "cunpack_common.h"
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#include "llk_unpack_common.h"
#include "risc_common.h"
#endif
#ifdef TRISC_MATH
#include "experimental/llk_math_matmul_reuse.h"
#include "llk_math_common.h"
#endif
#ifdef TRISC_PACK
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

namespace {

namespace sp = spans_in_place;

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;  // Conv2dCodegenActivation
constexpr uint32_t kCols = 2;                   // a pass's channel tiles
constexpr uint32_t kMostRows = 4;               // rows x kCols accumulators are half of DEST at most
static_assert(kCols == conv2d_sweep::kCols && kMostRows <= conv2d_sweep::kMostRows, "a pass is a sweep's accumulators");
constexpr uint32_t kTile = 32;
constexpr uint32_t kHalf = 16;  // the positions of a crossing tile-row in each of its output rows

constexpr uint32_t kernel_h = get_arg(args::kernel_h);
constexpr uint32_t kernel_w = get_arg(args::kernel_w);
constexpr uint32_t out_h = get_arg(args::out_h);
constexpr uint32_t out_w = get_arg(args::out_w);
constexpr uint32_t neo_rows = get_arg(args::neo_rows);
constexpr uint32_t row_tiles = kernel_w / 2;  // the K tiles of a window row: kernel_w sticks of 16 values
static_assert(kernel_w % 2 == 0 && sp::k_tiles == kernel_h * row_tiles, "a window row is whole K tiles");
static_assert(sp::n_tiles == kCols, "a pass takes the output's two channel tiles");
static_assert(sp::in_w == out_w + kernel_w - 1, "unit stride, no padding");
static_assert(out_w >= kTile && (out_w % kTile == 0 || out_w % kTile == kHalf), "a tile-row crosses at its half");
static_assert(kernel_h <= 7, "a tile-row's window rows in the bits of a byte");

#ifdef TRISC_UNPACK
using conv2d_l1::wait_word;

// SrcB <- the tile whose row q is the 32 values from the stick at `face` + q on, `face` the stick's position less the
// offset the pass wrote; `dvalid` 0 leaves the register open for the loads of a crossing tile-row's second half.
// LLK direct: see the head comment (mm_tilize_in0_unpack_in0).
template <uint32_t bfd, uint32_t dvalid>
ALWI void tilize_at(uint32_t face) {
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_unpacr::UNP_B, face);
    // A product that reads this tile takes no wait on SrcB's valid bit: see llk_math_matmul_reuse.h.
    TTI_UNPACR_TILIZE(0, 1 /*Cntr_Reset_mask*/, 0, 0, ckernel::p_unpacr::UNP_B, bfd, dvalid);
}

// SrcB's face `dst` <- the 16 sticks from the stick at position `stick` on (16 rows of 16 values).
// LLK direct: see the head comment (no compute-API call loads a tile's halves from two places).
template <uint32_t bfd, uint32_t dst, uint32_t dvalid>
ALWI void face_at(uint32_t stick) {
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, stick >> 6);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, ckernel::p_unpacr::UNP_B, stick & 63);
    // A product that reads this tile takes no wait on SrcB's valid bit: see llk_math_matmul_reuse.h.
    TTI_UNPACR1_FACE(dst, 0 /*Src_Face_Idx*/, 0, 0, bfd, dvalid);
}

// A pass of a NEO's run, by its tile-rows i: `face[i]`, the position of the first stick of window row 0 of tile-row
// i's first positions, less `offset`, the least position the pass's loads name (the unpacker's offset for the pass:
// a load's face counter is its position less that); bit i of `crossing`: tile-row i is a crossing one, and
// `bottom[i]` the position of the first stick of window row 0 of its second half; bit i of `staged[a]` /
// `staged_bottom[a]`: window row a of them is a seam row; `tail`: one of the pass's seam rows is a tail row.
struct Pass {
    uint16_t offset;
    uint16_t face[kMostRows];
    uint16_t bottom[kMostRows];
    uint8_t crossing;
    uint8_t tail;
    uint8_t staged[kernel_h];
    uint8_t staged_bottom[kernel_h];
};
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    static_assert(!DST_ACCUM_MODE, "a 16-bit accumulator: a pass's are half of DEST at most");
    constexpr DataFormat format = DataFormat::Float16_b;

    // This NEO's run of the core's tile-rows, in passes of up to kMostRows.
    const uint32_t core_rows = get_arg(args::rows);
    const uint32_t neo = get_my_thread_id();
    const uint32_t run_first = neo * neo_rows;
    if (core_rows <= run_first) {
        return;
    }
    const uint32_t own = core_rows - run_first < neo_rows ? core_rows - run_first : neo_rows;

#ifdef TRISC_UNPACK
    const LocalTensorAccessor<uint32_t> input_tensor(tensor::input);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = sp::l1_address(store_tensor);
    // The core's first tile-row: the position of its window row 0's input row (its first stick), its first output
    // column and its output row in the image. The rows of the core's own shard: positions local_first .. local_last
    // (of their first sticks); the rows ahead of them are head rows, staged from first_x on, the rows behind tail rows.
    const uint32_t first_x = get_arg(args::first_x);
    const uint32_t local_first = get_arg(args::local_first);
    const uint32_t local_last = get_arg(args::local_last);
    // Unpacker 0 loads the weight's tiles into SrcA, from the store. Unpacker 1 loads the window into SrcB: on its
    // first descriptor from the shard (its base under_sticks below it: a stick's position is its place from there),
    // on its second one from the staged rows, the head rows first; and the bias rows, on unpacker 0's descriptor.
    _llk_unpack_configure_binary_<ckernel::p_unpacr::UNP_A, ckernel::p_unpacr::UNP_B>(format, format);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        ckernel::DEFAULT_TENSOR_SHAPE,
        (sp::l1_address(input_tensor) - sp::under_sticks * sp::stick_bytes) >> 4,
        static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(
        ckernel::DEFAULT_TENSOR_SHAPE,
        (store + sp::seam_at - first_x * sp::stick_bytes) >> 4,
        static_cast<uint32_t>(format));
    _llk_unpack_matmul_tilize_in0_init_(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, 1);
    {
        // The source face counter counts sticks: a Z stride of one face row (the init's is a tile's two).
        ckernel::unpack::unpack_tilize_cfg_u cfg = {};
        cfg.f.src_z_stride = 1;
        cfg.f.dst_z_stride = 1;
        cfg.f.stride_val_source = 0;
        ckernel::trisc::cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = cfg.val[0];
    }

    // The run's tile-rows, laid out once (what the thread computes between a pass's last load and the next pass's
    // first is on the NEO's chain; this is done while the weights travel). The rule steps from tile-row to tile-row.
    Pass passes[(neo_rows + kMostRows - 1) / kMostRows];
    {
        // The NEO's first tile-row lies run_first tile-rows after the core's first, whose first position is at output
        // column first_col of output row first_row of its image: so many output rows on, and so many images.
        const uint32_t ahead = run_first * kTile + get_arg(args::first_col);
        const uint32_t down = ahead / out_w + get_arg(args::first_row);
        uint32_t col = ahead % out_w;     // the tile-row's first output column
        uint32_t out_row = down % out_h;  // its output row in the image
        // The position of the first stick of window row 0's input row: an input row an output row, and at an image's
        // end the window's reach more.
        uint32_t x = first_x + (ahead / out_w) * sp::in_w + (down / out_h) * (kernel_h - 1) * sp::in_w;
        const auto next_x = [&](uint32_t at, uint32_t row) __attribute__((always_inline)) {
            return at + sp::in_w + (row + 1 == out_h ? (kernel_h - 1) * sp::in_w : 0);
        };
        // The window rows of the positions whose window row 0 is at `at` that are seam rows: bit `bit` of rows[a].
        const auto mark_staged = [&](uint32_t at, uint8_t* rows, uint32_t bit, uint8_t& tail)
                                     __attribute__((always_inline)) {
            if (at < local_first || at + (kernel_h - 1) * sp::in_w > local_last) {
                for (uint32_t a = 0; a < kernel_h; ++a, at += sp::in_w) {
                    if (at < local_first || at > local_last) {
                        rows[a] |= bit;
                        tail = at > local_last ? 1 : tail;
                    }
                }
            }
        };
        for (uint32_t r = 0; r < own; ++r) {
            const uint32_t i = r % kMostRows;
            Pass& pass = passes[r / kMostRows];
            if (i == 0) {
                pass = Pass{};
                pass.offset = 0xffff;
            }
            const uint32_t top = x + col;
            pass.face[i] = static_cast<uint16_t>(top);  // (less the pass's offset, below)
            pass.offset = top < pass.offset ? top : pass.offset;
            mark_staged(x, pass.staged, 1u << i, pass.tail);
            if (col + kTile > out_w) {
                const uint32_t bottom = next_x(x, out_row);
                pass.crossing |= 1u << i;
                pass.bottom[i] = static_cast<uint16_t>(bottom);
                pass.offset = bottom < pass.offset ? bottom : pass.offset;
                mark_staged(bottom, pass.staged_bottom, 1u << i, pass.tail);
            }
            col += kTile;
            if (col >= out_w) {
                col -= out_w;
                x = next_x(x, out_row);
                out_row = out_row + 1 == out_h ? 0 : out_row + 1;
            }
            if (i + 1 == kMostRows || r + 1 == own) {
                for (uint32_t q = 0; q <= i; ++q) {
                    pass.face[q] -= pass.offset;
                }
            }
        }
    }

    // The weights and the seam rows of this call: the mark's packet is the last of the weights' multicast, and the
    // core's hart stores the seam rows' word once every read of them is acknowledged.
    const uint32_t nonce = get_arg(args::nonce);
    wait_word(store + sp::mark_at, sp::mark_word(nonce));
    wait_word(store + sp::seam_ready_at, sp::seam_word(nonce));
    bool tail_staged = false;  // the second descriptor is on the tail rows
#endif
#ifdef TRISC_MATH
    _llk_math_pack_sync_init_<DST_SYNC_MODE>();
    _llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(format, format);
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(format, format);
    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(format, format);
    mm_tilize_in0_block_init();
    _llk_math_matmul_reuse_bcast_rows_init_<DST_ACCUM_MODE>();
#endif
#ifdef TRISC_PACK
    const LocalTensorAccessor<uint32_t> output_tensor(tensor::output);
    // The ReLU by the packer: every pack of this kernel is an output tile.
    _llk_pack_hw_configure_<ckernel::p_pacr::PACK0, DST_ACCUM_MODE>(
        format, activation == ACT_RELU ? ckernel::ReluConfig::zero() : ckernel::ReluConfig::none());
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::DEFAULT_TENSOR_SHAPE, sp::l1_address(output_tensor) >> 4, static_cast<uint32_t>(format));
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
    _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
#endif

    for (uint32_t first = 0; first < own; first += kMostRows) {
        const uint32_t rows = own - first < kMostRows ? own - first : kMostRows;

        tile_regs_acquire();
        // The bias row of each channel tile, broadcast down the 32 rows of its accumulators of every tile-row: an
        // exact copy, onto which the products add. Both rows are loaded at once, channel tile 0's first; the sweep's
        // math half copies them (conv2d_sweep.hpp).
#ifdef TRISC_UNPACK
        _llk_unpack_matmul_tilize_in0_load_bcast_rows_<DST_ACCUM_MODE>(
            ckernel::trisc::BFD_ID_UNP0, sp::bias_tile(0), sp::bias_tile(1));
        _llk_unpack_matmul_tilize_in0_bcast_row_done_();
        const Pass& pass = passes[first / kMostRows];
        if (pass.tail && !tail_staged) {
            // The NEO has come to the tail rows: the second descriptor moves to them, once.
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(
                ckernel::DEFAULT_TENSOR_SHAPE,
                (store + sp::tail_at - (local_last + sp::in_w) * sp::stick_bytes) >> 4,
                static_cast<uint32_t>(format));
            tail_staged = true;
        }
        ckernel::cfg_rmw(THCON_UNPACKER1_REG0_TILIZE_SRC_ADDR_OFFSET_RMW, pass.offset);
        const uint32_t crossing = pass.crossing;
        // The load of a crossing tile-row i of the pass: of K tile `at` sticks into window row a. (Not inlined: one
        // tile-row of seven, and a sweep's stream of loads has the window's load at many places.)
        const auto crossing_load = [&](uint32_t i, uint32_t a, uint32_t at) __attribute__((noinline)) {
            const uint32_t face = pass.face[i] + at;
            if ((pass.staged[a] >> i) & 1) {
                tilize_at<ckernel::trisc::BFD_ID_UNP1_ALT, 0>(face);
            } else {
                tilize_at<ckernel::trisc::BFD_ID_UNP1, 0>(face);
            }
            const uint32_t bottom = pass.bottom[i] + at;
            if ((pass.staged_bottom[a] >> i) & 1) {
                face_at<ckernel::trisc::BFD_ID_UNP1_ALT, 2, 0>(bottom);
                face_at<ckernel::trisc::BFD_ID_UNP1_ALT, 3, 1>(bottom + 1);
            } else {
                face_at<ckernel::trisc::BFD_ID_UNP1, 2, 0>(bottom);
                face_at<ckernel::trisc::BFD_ID_UNP1, 3, 1>(bottom + 1);
            }
            // The face loads' tile and row counters: the bias rows' loads take them cleared.
            TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0);
        };
#endif

        // One sweep along K. K tile k is tile column k - a * row_tiles of window row a = k / row_tiles: its first
        // stick lies k_at sticks into the window's first row.
#ifdef TRISC_UNPACK
        // (the weights and the seam rows are whole in the store before the NEO's first load: no load waits)
        const auto there = []([[maybe_unused]] uint32_t k) __attribute__((always_inline)) {};
        const auto load_weight = [&](uint32_t k, uint32_t d) __attribute__((always_inline)) {
            _llk_unpack_matmul_tilize_in0_load_in1_(ckernel::trisc::BFD_ID_UNP0, sp::weight_tile(d, k));
        };
        // (a weight tile stays in the store for the call: the hand-back of its bank unpacks its first row again)
        // LLK direct: no compute-API call hands a source register back with the tile it holds.
        const auto keep_weight = [&](uint32_t k, uint32_t d) __attribute__((always_inline)) {
            _llk_unpack_matmul_tilize_in0_rewrite_in1_(ckernel::trisc::BFD_ID_UNP0, sp::weight_tile(d, k));
        };
        const auto load_window = [&](uint32_t k, uint32_t i) __attribute__((always_inline)) {
            const uint32_t a = k / row_tiles;
            const uint32_t k_at = a * sp::in_w + (k - a * row_tiles) * 2;
            if (crossing & (1u << i)) {
                crossing_load(i, a, k_at);
            } else if (pass.staged[a] & (1u << i)) {
                tilize_at<ckernel::trisc::BFD_ID_UNP1_ALT, 1>(pass.face[i] + k_at);
            } else {
                tilize_at<ckernel::trisc::BFD_ID_UNP1, 1>(pass.face[i] + k_at);
            }
        };
        // (the next K tile's weights ahead of its windows: a crossing tile-row's window is three unpacks)
        conv2d_sweep::loads<kMostRows, true /*weights_first*/>(
            rows, sp::k_tiles, there, load_weight, keep_weight, there, load_window);
#endif
#ifdef TRISC_MATH
        conv2d_sweep::pass<kMostRows>(rows, sp::k_tiles, format);
#endif

        tile_regs_commit();
        tile_regs_wait();
#ifdef TRISC_PACK
        // Accumulator (tile-row i of the pass, channel tile d) is output tile (run_first + first + i, d) of the shard.
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t d = 0; d < kCols; ++d) {
                _llk_pack_(
                    conv2d_sweep::dest_tile(i, d),
                    (run_first + first + i) * sp::n_tiles + d,
                    ckernel::DEFAULT_TENSOR_SHAPE);
            }
        }
#endif
        tile_regs_release();
    }
}
