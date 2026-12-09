// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm training compute (TRISC unpack / math / pack), regimes train_outer_resident /
// train_outer_stream / train_split_combine (op_design.md), fp32 DEST. Whole-channel regimes: a core owns whole
// channels; per channel stats_range -> derive_channel -> normalize_range. train_split_combine (split_mode): a core owns
// slices (c, i_lo, i_count) of one or more channels: stats_range of every slice (its S1/n, S2/n go to the writer, which
// sends them to the channel's root), derive_channel of each channel it roots (from the slices' sums the writer
// collected), then normalize_range of every slice with the (scale, shift) its root returned.
//
//   stats_range(a)  — S1 = sum select(x - a), S2 = sum select(x - a)^2 over a channel's tiles, RAW LLK (Perf 1,
//                     bn_stats_lreg.hpp): one DEST section for the whole range; per x tile copy_tile -> slot 1 and ONE
//                     SFPU call that folds the tile's 32 vectors into one S1 and one S2 vector (the padding selected
//                     out positionally, class per tile, before accumulating) added to the slot-0 accumulators, which
//                     stay in DEST across the range (no per-tile pack); then one cross-lane sum (SFPTRANSP + SFPSHFT2
//                     butterfly) * 1/n and two packs straight into cb_moments_raw (S1 / n, S2 / n in vector 0; n = the
//                     channel's logical count, so slices' values add). a = a sample of the channel, so the pass runs
//                     as the tiles arrive (resident: overlapped with the reads); the same for every slice of a
//                     channel. stats_passes = 2 (whole-channel resident only) repeats the pass centered on the first
//                     pass's mean (R2's centered numerics).
//   derive_channel  — ONE chain: CopyTile(S1/n), CopyTile(S2/n) -> bn::ChannelDerive (mean = a + S1/n,
//                     var = max(S2/n - (S1/n)^2, 0), invstd = rsqrt(var + eps), scale = [w *] invstd,
//                     shift = [b -] mean * scale, and in train the running updates rm + m (mean - rm),
//                     rv + m (var n/(n-1) - rv), on one SFPU vector) -> the derive tile packed into cb_channel_scalars
//                     (read back by value, or to the writer in split mode) and cb_gather_values (the group writer's
//                     record). The parameters are read by value from the staged row-0 chunks (read_tile_value).
//   normalize_range — per block, ONE chain: CopyTile(x) -> bn::AffineSelect (x * scale + shift and the positional
//                     padding select in one fused SFPU pass, class per tile; eval's element) -> PackTile per tile.
//
// Raw API: read_tile_value (no helper moves an L1 value into the SFPU parameter of a chain element, op_design.md
// "Helpers considered and rejected") and stats_range (below). Every other compute phase is eltwise_chain.
// Helper bypass (Perf 1, measured): stats_range bypasses ckl::eltwise_chain and ckl::reduce_mean. The chain acquires /
// releases (and clears) DEST per tile and hands results only to the packer, so it cannot keep an accumulator in DEST
// across tiles; reduce_mean's AccumulateViaAdd SCALAR path re-unpacks each fp32 partial and runs two full-tile SFPU
// reduce passes (~1 us per call) to collapse 1024 positions that are, in a channels-outer tile, all one channel.
// Measured (train_resnet50_layer1 (16, 64, 56, 56), DRAM traffic stubbed): stats 10.0 -> 4.9 us, reduce 2.6 -> 0.15 us
// per core; whole op 49.9 -> 47.2 us; (1, 256, 64, 64) 19.7 -> 17.2 us. Do not restore the chain + reduce_mean. Helper
// substitutions (Refinement 5): (1) the Phase 0 Mask element and its cb_pad_masks operand (CopyTile(mask) + Mask, plus
// SubUnary / MulBinary / MulUnary / AddUnary passes) are replaced by the fused custom SFPU elements ShiftedMoments /
// AffineSelect (bn_sfpu_affine.hpp; ShiftedMoments itself replaced by stats_range's raw pass in Perf 1): no library
// element fuses a shift, a positional select and a square (or a MAD and a positional select), and the mask tile's
// second CopyTile made every chain re-init per class grid. (2) The per-channel derive chains (MulBinary / SubBinary /
// Relu / AddUnary / Rsqrt / CopyDest / MulUnary / RsubUnary / Negative / SubUnary, three chains, cb_moments between
// them) are replaced by ChannelDerive: the library elements run whole 32-vector tile passes (no vector-mode scoping)
// for one value per channel — about forty tile passes, 4.3 us on the critical path of every slice of the channel;
// ChannelDerive runs one vector and reuses the LLK rsqrt body.
//
// Precision: x is copied to DEST unrounded (bf16 exact; float32 x tagged UnpackToDestFp32 by the host);
// every subtraction, square, accumulation and the within-tile sum run in fp32 on the SFPU (two-level summation: per
// tile, then across tiles), fp32 copy_tile reloads of the UnpackToDestFp32-tagged fp32 intermediates.

#include <cstdint>
#include <type_traits>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/activations.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "channel_window.hpp"
#include "bn_compute.hpp"
#include "bn_stats_lreg.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;
using ckl::Dst;

namespace {

// One page of a caller-managed fp32 intermediate (moments_raw / moments), selected by its Offset base.
template <uint32_t cb>
constexpr auto page_in = ckl::input(
    cb,
    ckl::WaitPolicy::None,
    ckl::PopPolicy::None,
    ckl::InputTileMapping::Scalar,
    ckl::DataFormatReconfig::Enabled,
    ckl::TileAddressing::Offset);

// One page of a caller-managed output window (reserve before, push after the chain).
template <uint32_t cb>
constexpr auto page_out = ckl::output(
    cb, ckl::ReservePolicy::None, ckl::PushPolicy::None, ckl::DataFormatReconfig::Enabled, ckl::TileAddressing::Offset);

// A channel parameter's fp32 bits, read by value from its staged row-0 chunk (slot layout).
template <bool param_is_fp32, uint32_t slot_elems, uint32_t table_tiles>
ALWI uint32_t param_bits(uint32_t param_slot, uint32_t pt_lo, uint32_t c) {
    const uint32_t e = bn::window_element(pt_lo, c, slot_elems);
    const uint32_t page = param_slot * table_tiles + e / bn::TILE_ELEMS;
    const uint32_t offset = e % bn::TILE_ELEMS;
    if constexpr (param_is_fp32) {
        return ckernel::read_tile_value(bn::cb_param_rows, page, offset);
    } else {
        const uint32_t word = ckernel::read_tile_value(bn::cb_param_rows, page, offset >> 1);
        return ((offset & 1) ? (word >> 16) : (word & 0xFFFFu)) << 16;
    }
}

}  // namespace

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py, _train_compute_ct) ----
    namespace ct = ::aten_batch_norm::train_compute_ct;
    namespace rt = ::aten_batch_norm::train_compute_rt;
    namespace common = ::aten_batch_norm::train_compute_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);
    constexpr uint32_t ht_tiles = get_compile_time_arg_val(ct::HT_TILES);
    constexpr uint32_t wt_tiles = get_compile_time_arg_val(ct::WT_TILES);
    constexpr bool has_row_pad = get_compile_time_arg_val(ct::HAS_ROW_PAD) != 0;
    constexpr bool has_col_pad = get_compile_time_arg_val(ct::HAS_COL_PAD) != 0;
    constexpr uint32_t table_tiles = get_compile_time_arg_val(ct::TABLE_TILES);
    constexpr uint32_t slot_elems = get_compile_time_arg_val(ct::SLOT_ELEMS);
    constexpr uint32_t window_channels_max = get_compile_time_arg_val(ct::WINDOW_CHANNELS_MAX);
    constexpr uint32_t num_params = get_compile_time_arg_val(ct::NUM_PARAMS);
    constexpr uint32_t weight_slot = get_compile_time_arg_val(ct::WEIGHT_SLOT);
    constexpr uint32_t bias_slot = get_compile_time_arg_val(ct::BIAS_SLOT);
    constexpr uint32_t rmean_slot = get_compile_time_arg_val(ct::RMEAN_SLOT);
    constexpr uint32_t rvar_slot = get_compile_time_arg_val(ct::RVAR_SLOT);
    constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;
    constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
    constexpr bool has_stats = get_compile_time_arg_val(ct::HAS_STATS) != 0;
    constexpr uint32_t channel_tiles = get_compile_time_arg_val(ct::CHANNEL_TILES);
    constexpr bool resident = get_compile_time_arg_val(ct::RESIDENT) != 0;
    constexpr uint32_t num_channels = get_compile_time_arg_val(ct::NUM_UNITS);
    constexpr bool x_is_fp32 = get_compile_time_arg_val(ct::X_IS_FP32) != 0;
    constexpr bool param_is_fp32 = get_compile_time_arg_val(ct::PARAM_IS_FP32) != 0;
    constexpr uint32_t num_gather_values = get_compile_time_arg_val(ct::NUM_GATHER_VALUES);
    constexpr uint32_t h_valid_last = get_compile_time_arg_val(ct::H_VALID_LAST);
    constexpr uint32_t w_valid_last = get_compile_time_arg_val(ct::W_VALID_LAST);
    constexpr uint32_t stats_passes = get_compile_time_arg_val(ct::STATS_PASSES);  // 2: centered second pass
    constexpr bool split_mode = get_compile_time_arg_val(ct::SPLIT_MODE) != 0;     // train_split_combine
    constexpr uint32_t max_parts = get_compile_time_arg_val(ct::MAX_PARTS);        // split: slices per core

    constexpr uint32_t rows_pages = num_params * table_tiles;
    static_assert(split_mode || channel_tiles % block_tiles == 0, "block_tiles must divide channel_tiles");
    static_assert(stats_passes == 1 || (stats_passes == 2 && resident && !split_mode), "centered pass: resident");

    // ---- runtime args ----
    const uint32_t c_lo = get_arg_val<uint32_t>(rt::C_LO);  // split: the channels this core roots
    const uint32_t c_count = get_arg_val<uint32_t>(rt::C_COUNT);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(common::EPS_BITS);
    const uint32_t n_count = get_common_arg_val<uint32_t>(common::N_COUNT);  // logical elements per channel
    [[maybe_unused]] const uint32_t momentum_bits = get_common_arg_val<uint32_t>(common::MOMENTUM_BITS);
    [[maybe_unused]] const uint32_t unbias_bits = get_common_arg_val<uint32_t>(common::UNBIAS_BITS);  // n / (n - 1)
    constexpr uint32_t parts_args = rt::PARTS;  // split: (c, i_lo, i_count) per slice
    static_assert(rt::PART_WORDS == 3, "slice args are (c, i_lo, i_count)");

    compute_kernel_hw_startup(bn::cb_x_tiles, bn::cb_x_tiles, bn::cb_out_tiles);

    DataflowBuffer rows(bn::cb_param_rows);
    DataflowBuffer x_tiles(bn::cb_x_tiles);
    DataflowBuffer out_tiles(bn::cb_out_tiles);
    DataflowBuffer moments_raw(bn::cb_moments_raw);
    DataflowBuffer moments(bn::cb_moments);
    DataflowBuffer scalars(bn::cb_channel_scalars);
    DataflowBuffer gather(bn::cb_gather_values);

    // The block's per-tile (scale, shift, class): one channel per block, the class from the tile's (H, W) position.
    static bn::AffineTile block_info[block_tiles];
    auto fill_block = [&](bn::TileCursor& cur, uint32_t n, uint32_t scale_bits, uint32_t shift_bits) {
        for (uint32_t i = 0; i < n; ++i) {
            block_info[i] = bn::AffineTile{scale_bits, shift_bits, cur.tile_class()};
            cur.advance();
        }
    };

    // stats_range: S1 / n, S2 / n of n_tiles tiles of one channel (its tiles i_lo .. i_lo + n_tiles), the first at
    // x-front offset `base` (resident: cumulative waits, the tiles stay; stream: per-block wait / pop), pushed to
    // cb_moments_raw (2 pages, vector 0 of each). Blocks of at most block_tiles (ragged at a slice's end). RAW LLK
    // (kernel head): slot 0 = the S1 / S2 accumulator vectors, slot 1 = the x tile, one DEST section for the range.
    const float inv_n_f = 1.0f / static_cast<float>(n_count);
    uint32_t inv_n_bits = 0;
    __builtin_memcpy(&inv_n_bits, &inv_n_f, sizeof(inv_n_bits));
    auto stats_range = [&](uint32_t a_bits, uint32_t base, uint32_t i_lo, uint32_t n_tiles) {
        const uint32_t neg_a_bits = a_bits ^ 0x80000000u;
        {
            MaybeDeviceZoneScope("compute_stats");
            bn::TileCursor cur;  // one-channel cursor: the tile classes of its blocks
            cur.init(plane_tiles, 1, ht_tiles, wt_tiles, has_row_pad, has_col_pad, i_lo);
            tile_regs_acquire();
            reconfig_data_format_srca(bn::cb_x_tiles);
            copy_init(bn::cb_x_tiles);
            bn::affine_select_tile_init();  // the plain unary-SFPU init (ADDR_MOD_7)
            bnst::zero_acc();
            for (uint32_t done = 0; done < n_tiles;) {
                const uint32_t n = n_tiles - done < block_tiles ? n_tiles - done : block_tiles;
                uint32_t block_base = 0;
                {
                    MaybeDeviceZoneScope("compute_stats_wait_x");
                    if constexpr (resident) {
                        x_tiles.wait_front(base + done + n);  // cumulative: the tiles stay resident
                        block_base = base + done;
                    } else {
                        x_tiles.wait_front(n);
                    }
                }
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t cls = cur.tile_class();
                    cur.advance();
                    MATH(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU));  // slot 1 is reused per tile
                    copy_tile(bn::cb_x_tiles, block_base + i, 1);
                    bnst::acc_tile_ilv_class<h_valid_last, w_valid_last>(neg_a_bits, cls);
                }
                if constexpr (!resident) {
                    x_tiles.pop_front(n);
                }
                done += n;
            }
        }
        MaybeDeviceZoneScope("compute_reduce");
        bnst::finalize(inv_n_bits);  // cross-lane sum * 1/n into vector 0 of slots 0 (S1) and 1 (S2)
        tile_regs_commit();
        moments_raw.reserve_back(bn::STAT_PARTIAL_PAGES);
        tile_regs_wait();
        pack_reconfig_data_format(bn::cb_moments_raw);
        pack_reconfig_l1_acc(0);
        pack_tile<true>(0, bn::cb_moments_raw, 0);
        pack_tile<true>(1, bn::cb_moments_raw, 1);
        tile_regs_release();
        moments_raw.push_back(bn::STAT_PARTIAL_PAGES);
    };

    // derive_moments (the centered pass's first mean only) from S1/n, S2/n at the front of cb_in (2 pages, waited here,
    // popped): mean = a + d, var = max(q - d^2, 0), d = S1/n, q = S2/n; leaves (mean, var) at the front of cb_moments
    // (2 pages, waited).
    auto derive_moments = [&](auto cb_in_tag, uint32_t a_bits) {
        constexpr uint32_t cb_in = decltype(cb_in_tag)::value;
        DataflowBuffer moments_in(cb_in);
        moments_in.wait_front(bn::STAT_PARTIAL_PAGES);
        moments.reserve_back(bn::STAT_PARTIAL_PAGES);
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::CopyTile<page_in<cb_in>, Dst::D0>{moments_in, 0},
            ckl::CopyTile<page_in<cb_in>, Dst::D1>{moments_in, 1},
            ckl::MulBinary<Dst::D0, Dst::D0, Dst::D2>{},
            ckl::SubBinary<Dst::D1, Dst::D2, Dst::D1>{},
            ckl::Relu<Dst::D1>{},
            ckl::AddUnary<Dst::D0>{a_bits},
            ckl::PackTile<page_out<bn::cb_moments>, Dst::D0>{moments, 0},
            ckl::PackTile<page_out<bn::cb_moments>, Dst::D1>{moments, 1});
        moments_in.pop_front(bn::STAT_PARTIAL_PAGES);
        moments.push_back(bn::STAT_PARTIAL_PAGES);
        moments.wait_front(bn::STAT_PARTIAL_PAGES);
    };
    using moments_raw_in = std::integral_constant<uint32_t, bn::cb_moments_raw>;

    // Channel window of the staged parameter rows (same rule and order as the reader), opened where it is first
    // needed: the reader pushes a window's rows after its first channel's first pass (cb_param_rows: 2 windows).
    bn::ChannelWindow window{};
    bool have_window = false;
    auto use_window = [&](uint32_t c, uint32_t remaining) {
        if constexpr (num_params > 0) {
            if (!have_window || c > window.hi) {
                if (have_window) {
                    rows.pop_front(rows_pages);
                }
                window = bn::open_channel_window(c, remaining, num_channels, window_channels_max);
                have_window = true;
                MaybeDeviceZoneScope("compute_wait_rows");
                rows.wait_front(rows_pages);
            }
        }
    };

    // derive_channel: the channel's six scalars from S1/n, S2/n at the front of cb_in (2 pages, waited here, popped)
    // in ONE chain — CopyTile x 2 -> bn::ChannelDerive (one fused SFPU vector) -> the derive tile packed into
    // cb_channel_scalars (scale, shift) and cb_gather_values (the group writer's record), one page each.
    auto derive_channel = [&](auto cb_in_tag, uint32_t c, uint32_t a_bits) {
        constexpr uint32_t cb_in = decltype(cb_in_tag)::value;
        bn::ChannelDeriveArgs args{a_bits, eps_bits, 0u, 0u, 0u, 0u, momentum_bits, unbias_bits};
        if constexpr (has_weight) {
            args.weight_bits = param_bits<param_is_fp32, slot_elems, table_tiles>(weight_slot, window.pt_lo, c);
        }
        if constexpr (has_bias) {
            args.bias_bits = param_bits<param_is_fp32, slot_elems, table_tiles>(bias_slot, window.pt_lo, c);
        }
        if constexpr (has_stats) {
            args.rmean_bits = param_bits<param_is_fp32, slot_elems, table_tiles>(rmean_slot, window.pt_lo, c);
            args.rvar_bits = param_bits<param_is_fp32, slot_elems, table_tiles>(rvar_slot, window.pt_lo, c);
        }
        DataflowBuffer moments_in(cb_in);
        {
            MaybeDeviceZoneScope("compute_wait_moments");
            moments_in.wait_front(bn::STAT_PARTIAL_PAGES);
        }
        MaybeDeviceZoneScope("compute_derive");
        scalars.reserve_back(1);
        gather.reserve_back(1);
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::CopyTile<page_in<cb_in>, Dst::D0>{moments_in, 0},
            ckl::CopyTile<page_in<cb_in>, Dst::D1>{moments_in, 1},
            bn::ChannelDerive<has_weight, has_bias, has_stats>{&args},
            ckl::PackTile<page_out<bn::cb_channel_scalars>, Dst::D0>{scalars, 0},
            ckl::PackTile<page_out<bn::cb_gather_values>, Dst::D0>{gather, 0});
        moments_in.pop_front(bn::STAT_PARTIAL_PAGES);
        scalars.push_back(1);
        gather.push_back(1);
    };

    // normalize_range: n_tiles tiles of one channel (its tiles i_lo ..) at the x front, one fused affine + select
    // chain per block of at most block_tiles, x popped per block, out pushed per tile.
    auto normalize_range = [&](uint32_t scale_bits, uint32_t shift_bits, uint32_t i_lo, uint32_t n_tiles) {
        MaybeDeviceZoneScope("compute_normalize");
        bn::TileCursor cur;
        cur.init(plane_tiles, 1, ht_tiles, wt_tiles, has_row_pad, has_col_pad, i_lo);
        for (uint32_t done = 0; done < n_tiles;) {
            const uint32_t n = n_tiles - done < block_tiles ? n_tiles - done : block_tiles;
            x_tiles.wait_front(n);  // resident: already there
            fill_block(cur, n, scale_bits, shift_bits);
            bn::affine_block_resident<h_valid_last, w_valid_last>(x_tiles, out_tiles, 0, n, block_info);
            x_tiles.pop_front(n);
            done += n;
        }
    };

    if constexpr (split_mode) {
        // ---- train_split_combine: every slice's sums -> the writer (to the channel's root); the rooted channels'
        // scalars from the slices' summed moments; then every slice normalized with the (scale, shift) its root
        // returned. Shift a = the channel's sample (element 0 of one fixed tile of it, read by the reader), common to
        // all its slices, so the slices' S1 / n, S2 / n add exactly as one pass over the channel. ----
        const uint32_t num_parts = get_arg_val<uint32_t>(rt::NUM_PARTS);
        DataflowBuffer samples(bn::cb_samples);
        {
            MaybeDeviceZoneScope("compute_wait_samples");
            samples.wait_front(num_parts);
        }
        uint32_t part_a[max_parts];
        for (uint32_t j = 0; j < num_parts; ++j) {
            const uint32_t word = ckernel::read_tile_value(bn::cb_samples, j, 0);
            part_a[j] = x_is_fp32 ? word : ((word & 0xFFFFu) << 16);
        }
        uint32_t base = 0;
        for (uint32_t j = 0; j < num_parts; ++j) {
            const uint32_t i_lo = get_arg_val<uint32_t>(parts_args + 3 * j + 1);
            const uint32_t i_count = get_arg_val<uint32_t>(parts_args + 3 * j + 2);
            stats_range(part_a[j], base, i_lo, i_count);  // cb_moments_raw -> writer
            base += i_count;
        }
        for (uint32_t c = c_lo; c < c_lo + c_count; ++c) {
            // The root holds the channel's first slice (i_lo = 0); every slice of c shares the channel's shift.
            uint32_t a_bits = 0;
            for (uint32_t j = 0; j < num_parts; ++j) {
                if (get_arg_val<uint32_t>(parts_args + 3 * j) == c) {
                    a_bits = part_a[j];
                }
            }
            use_window(c, c_lo + c_count - c);
            // cb_channel_scalars / cb_gather_values -> writer (to the slices, to the group writer)
            derive_channel(std::integral_constant<uint32_t, bn::cb_moments_sum>{}, c, a_bits);
        }
        DataflowBuffer part_scalars(bn::cb_part_scalars);
        {
            MaybeDeviceZoneScope("compute_wait_scalars");  // the combine round trip (slices -> root -> slices)
            part_scalars.wait_front(1);
        }
        for (uint32_t j = 0; j < num_parts; ++j) {
            const uint32_t i_lo = get_arg_val<uint32_t>(parts_args + 3 * j + 1);
            const uint32_t i_count = get_arg_val<uint32_t>(parts_args + 3 * j + 2);
            normalize_range(
                ckernel::read_tile_value(bn::cb_part_scalars, 0, 2 * j),
                ckernel::read_tile_value(bn::cb_part_scalars, 0, 2 * j + 1),
                i_lo,
                i_count);
        }
        part_scalars.pop_front(1);
        samples.pop_front(num_parts);
    } else {
        for (uint32_t c = c_lo; c < c_lo + c_count; ++c) {
            // ---- statistics: shifted by a sample of the channel (element (0, 0) of its first tile: valid) ----
            {
                MaybeDeviceZoneScope("compute_wait_x_first");
                x_tiles.wait_front(1);
            }
            const uint32_t sample_word = ckernel::read_tile_value(bn::cb_x_tiles, 0, 0);
            const uint32_t sample_bits = x_is_fp32 ? sample_word : ((sample_word & 0xFFFFu) << 16);
            stats_range(sample_bits, 0, 0, channel_tiles);
            uint32_t a_bits = sample_bits;
            if constexpr (stats_passes == 2) {
                // Centered second pass over the resident tiles: a = the first pass's mean.
                derive_moments(moments_raw_in{}, sample_bits);
                a_bits = ckernel::read_tile_value(bn::cb_moments, 0, 0);
                moments.pop_front(bn::STAT_PARTIAL_PAGES);
                stats_range(a_bits, 0, 0, channel_tiles);
            }

            // ---- derive_channel, scale / shift read back by value ----
            use_window(c, c_lo + c_count - c);
            derive_channel(moments_raw_in{}, c, a_bits);
            scalars.wait_front(1);
            const uint32_t scale_bits =
                ckernel::read_tile_value(bn::cb_channel_scalars, 0, bn::derive_word(bn::DERIVE_SCALE));
            const uint32_t shift_bits =
                ckernel::read_tile_value(bn::cb_channel_scalars, 0, bn::derive_word(bn::DERIVE_SHIFT));
            scalars.pop_front(1);

            // ---- normalize ----
            normalize_range(scale_bits, shift_bits, 0, channel_tiles);
        }
    }

    if constexpr (num_params > 0) {
        if (have_window) {
            rows.pop_front(rows_pages);
        }
    }
}
