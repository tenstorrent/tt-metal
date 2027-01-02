// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <numeric>

#include "api/compute/pack_untilize.h"
#include "api/compute/reduce.h"
#include "api/compute/tilize.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/add_int_sfpu.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"

#define ALWI inline __attribute__((always_inline))

#define FACE_HEIGHT 16
#define FACE_WIDTH 16
#define TILE_HEIGHT 32
#define TILE_WIDTH 32

// out_cb is the borrowed output shard and compute is its only producer and consumer (self-loop): the result
// stays resident, so pop each block right after it is pushed to leave the buffer balanced. dummy_unpack
// orders the pop after the wait on Quasar (nothing unpacks this buffer, and a bare wait_front -> pop_front
// traps the unpacker).
template <typename DFB>
ALWI void release_out_pages(DFB& out_cb, uint32_t num_pages) {
    out_cb.wait_front(num_pages);
    dummy_unpack(out_cb.get_id());
    out_cb.pop_front(num_pages);
}

void kernel_main() {
    // NOTE: here it is assumed that in_ntiles_hw == 1. General cases not handled yet. When ntiles_hw > 1 the large
    // kernel is called
    constexpr uint32_t in_ntiles_c = get_arg(args::in_ntiles_c);
    constexpr uint32_t window_size_hw = get_arg(args::window_size_hw);

    constexpr uint32_t max_out_sticks_per_core = get_arg(args::max_out_sticks_per_core);
    constexpr uint32_t in_c = get_arg(args::in_c);
    constexpr uint32_t in_nblocks_c = get_arg(args::in_nblocks_c);
    constexpr uint32_t max_sticks_for_reduction = get_arg(args::max_sticks_for_reduction);

    // CB ids are Metal 2.0 DFB tokens. Keep the legacy variable names so the rest of the
    // kernel (DataflowBuffer construction and LLK calls taking a uint32_t CB id) is unchanged;
    // dfb::<name> converts implicitly to uint32_t.
    constexpr auto in_cb_id_0 = dfb::in_cb_0;
    constexpr auto in_scalar_cb_id_0 = dfb::in_scalar_cb_0;
    constexpr auto out_cb_id = dfb::out_cb;
    constexpr bool one_scalar_per_core = get_arg(args::one_scalar_per_core);
    constexpr bool is_output_tiled = get_arg(args::is_output_tiled);  // 1 = TILED, 0 = ROW_MAJOR
    constexpr bool is_output_block_format = (bool)get_arg(args::is_output_block_format);
#ifdef OUTPUT_TILED
    constexpr auto pre_tilize_cb_id = dfb::pre_tilize_cb;
    // fast_tilize_cb_id is a consumer-view alias of pre_tilize_cb_id (same L1 region,
    // full-tile face_geometry = {face_r_dim=16, num_faces=4}). Used as the input operand
    // to fast_tilize so the unpacker/math read the correct face count from CB metadata.
    constexpr auto fast_tilize_cb_id = dfb::fast_tilize_cb;
#endif
    constexpr bool last_tile_is_partial = in_c % TILE_WIDTH != 0;
    // QSR: match num_faces_in_input_tile_for_cb in the pool factory. The reduce-col strided tilize
    // requires a full 32x32 (4-face) SrcA tile, so always reduce 4 faces; padding rows [window,32) hold
    // the pool identity so the extra reduced rows are a no-op. (On Quasar reduce_tile_math ignores this
    // num_faces arg and uses the CB face-geometry metadata, but keep it coherent.)
    constexpr uint32_t num_faces_in_input_tile = 4;
    // "Single partial tile per core that fits in one face": when there is only one output tile
    // per core (in_c < TILE_WIDTH) and it fits in a single face (in_c <= FACE_WIDTH), pack just
    // one face for that tile. The host correspondingly aligns output_shard_width to FACE_WIDTH,
    // so the per-shard layout has no internal padding and downstream consumers (e.g.
    // sharded_to_interleaved) read contiguous data.
    constexpr bool single_partial_fits_in_face = last_tile_is_partial && in_c <= FACE_WIDTH;
    constexpr uint32_t num_faces_in_output_tile = single_partial_fits_in_face ? 1 : 2;
    // When the last tile has exactly FACE_WIDTH valid channels (channels % 32 == 16) OR the only
    // tile is partial-fits-in-one-face, pack 1 face for the last tile.
    constexpr uint32_t num_faces_in_last_output_tile =
        last_tile_is_partial && (in_c % TILE_WIDTH == FACE_WIDTH || single_partial_fits_in_face) ? 1 : 2;

    constexpr bool is_avg_pool = REDUCE_OP == PoolType::AVG;
    constexpr bool is_large_kernel = window_size_hw > max_sticks_for_reduction;
    // The host factory resolves DEST-capacity limits (fp32 vs fp16, half-sync vs full-sync) and
    // equal-width c-block constraints into a single value; kernels consume it directly.
    constexpr uint32_t MAX_TILES_PER_REDUCTION = get_arg(args::max_tiles_per_reduction);
    constexpr uint32_t max_tiles_per_iter =
        in_ntiles_c < MAX_TILES_PER_REDUCTION ? in_ntiles_c : MAX_TILES_PER_REDUCTION;
    constexpr uint32_t partial_iter_output_tiles =
        in_ntiles_c % MAX_TILES_PER_REDUCTION == 0 ? max_tiles_per_iter : in_ntiles_c % MAX_TILES_PER_REDUCTION;
    static_assert(partial_iter_output_tiles == max_tiles_per_iter, "c-blocks must all be the same width");

    static_assert(REDUCE_OP == PoolType::MAX || REDUCE_OP == PoolType::AVG, "Only supports REDUCE_OP = MAX or AVG");
    constexpr bool neginf_srca_maxpool = (REDUCE_OP == PoolType::MAX) ? true : false;
    constexpr bool zero_srca_avgpool = (REDUCE_OP == PoolType::AVG) ? true : false;

    // tilize reconfiguration can be beneficial when we have a wide tensor with a non MAX_TILES_PER_REDUCTION number of
    // C tiles, but we only use it when the window size fits within a face such that the tilize can be done only on the
    // rows populated with data, otherwise we need to call clear_out_tiles between reconfigs to avoid untilizing junk
    // data which is much slower than just untilizing the entire MAX_TILES_PER_REDUCTION
    constexpr bool tilize_reconfig = in_nblocks_c > 1 && in_ntiles_c % MAX_TILES_PER_REDUCTION != 0 &&
                                     window_size_hw <= FACE_HEIGHT && !last_tile_is_partial;

    // tilize_untilize_cb references pre_tilize_cb_id at parse time, so gate the name selection
    // at the preprocessor (an `is_output_tiled ? ...` ternary would still name-look-up
    // pre_tilize_cb_id on the non-tiled build, where that DFB token is not emitted).
#ifdef OUTPUT_TILED
    constexpr uint32_t tilize_untilize_cb = pre_tilize_cb_id;
#else
    constexpr uint32_t tilize_untilize_cb = out_cb_id;
#endif

    DataflowBuffer in_scalar_cb_0(in_scalar_cb_id_0);
    DataflowBuffer in_cb_0(in_cb_id_0);
    DataflowBuffer out_cb(out_cb_id);
#ifdef OUTPUT_TILED
    DataflowBuffer pre_tilize_cb(pre_tilize_cb_id);
    DataflowBuffer fast_tilize_cb(fast_tilize_cb_id);
#endif

    // Packer dest is baked at init (hw_startup + pack_untilize_dest_init) and must match the CB
    // the per-stick loop packs into. tilizeA_B_reduce_init only programs unpack+math (no ocb).
#ifdef ARCH_QUASAR
    // The Quasar pack reads DEST in the layout of the output tile (1 row), so the reduce must write that layout.
    constexpr bool dense_tiles = true;
#else
    constexpr bool dense_tiles = false;
#endif
#if defined(ARCH_QUASAR) && !defined(OUTPUT_TILED)
    // Threads pack neighbouring output sticks at the same time, so a stick must not spill into the next one: out_cb has
    // 1x32 tiles when the stick is a whole number of them and 1x16 tiles otherwise.
    constexpr uint32_t out_stick_faces = get_arg(args::out_stick_faces);
    constexpr uint32_t out_tile_faces = out_stick_faces % 2 == 0 ? 2 : 1;
    constexpr uint32_t out_stick_tiles = out_stick_faces / out_tile_faces;
    constexpr uint32_t c_block_out_tiles = max_tiles_per_iter * 2 / out_tile_faces;
    // Tiles per pack call: a whole c-block, or less when the last c-block has an odd number of faces.
    constexpr uint32_t out_tiles_per_pack =
        in_nblocks_c == 1 ? out_stick_tiles : std::gcd(out_stick_tiles, c_block_out_tiles);
#endif
    compute_kernel_hw_startup(in_cb_id_0, in_scalar_cb_id_0, tilize_untilize_cb);
    tilizeA_B_reduce_init<neginf_srca_maxpool, zero_srca_avgpool, DST_ACCUM_MODE, dense_tiles>(
        in_cb_id_0, in_scalar_cb_id_0, max_tiles_per_iter);

#if defined(ARCH_QUASAR) && !defined(OUTPUT_TILED)
    pack_untilize_dest_init<out_tiles_per_pack, out_stick_tiles>(out_cb_id);
#else
    pack_untilize_dest_init<max_tiles_per_iter, in_ntiles_c>(tilize_untilize_cb);
#endif

    constexpr uint32_t remaining_elems = window_size_hw % max_sticks_for_reduction;
    constexpr uint32_t interm_reduction_chunks =
        remaining_elems ? window_size_hw / max_sticks_for_reduction + 1 : window_size_hw / max_sticks_for_reduction;

    // wait for initialization to complete
    if constexpr (one_scalar_per_core) {
        in_scalar_cb_0.wait_front(1);
    }

    // if max out sticks is non-zero then this will be used as the number of out sticks for every core
    // otherwise the runtime args are referenced for core-specific number of out sticks, for Pool2D
    // runtime args are used while for grid sample the max out sticks is set
    const uint32_t num_out_sticks_this_cluster =
        max_out_sticks_per_core ? max_out_sticks_per_core : get_arg(args::out_nhw_this_core);
    // This lane's share: the reader deals sticks round-robin (stick i -> lane i % T), so lane t owns
    // quotient + 1 sticks for t < sticks % T and quotient otherwise — no divisibility required.
    // get_num_threads()/get_my_thread_id() are 1/0 off Quasar.
    const uint32_t num_threads = get_num_threads();
    const uint32_t num_out_sticks_per_thread =
        num_out_sticks_this_cluster / num_threads +
        (get_my_thread_id() < num_out_sticks_this_cluster % num_threads ? 1u : 0u);
    uint32_t last_tile_height =
        num_out_sticks_this_cluster % TILE_HEIGHT == 0 ? TILE_HEIGHT : num_out_sticks_this_cluster % TILE_HEIGHT;

    uint32_t tilize_stick_counter = 0;
    uint32_t tilize_stick_total = 0;
    for (uint32_t n = 0; n < num_out_sticks_per_thread; ++n) {
        const uint32_t curr_scalar_cb_id = in_scalar_cb_id_0;
        const uint32_t curr_in_cb_id = in_cb_id_0;
        auto& curr_scalar_cb = in_scalar_cb_0;
        auto& curr_in_cb = in_cb_0;
        if constexpr (!one_scalar_per_core) {
            curr_scalar_cb.wait_front(1);
        }
        if (is_output_tiled && !tilize_stick_counter) {
            out_cb.reserve_back(in_ntiles_c);
        }
        for (uint32_t c_i = 0; c_i < in_nblocks_c; c_i++) {
            const bool last_c_block = c_i == in_nblocks_c - 1;
            const uint32_t tiles_to_reduce =
                tilize_reconfig ? (last_c_block ? partial_iter_output_tiles : max_tiles_per_iter) : max_tiles_per_iter;
            const uint32_t number_of_tiles = last_c_block ? partial_iter_output_tiles : max_tiles_per_iter;
            const uint32_t output_faces =
                (last_tile_is_partial && last_c_block &&
                 (in_c % TILE_WIDTH == FACE_WIDTH || single_partial_fits_in_face))
                    ? (number_of_tiles - 1) * num_faces_in_output_tile + num_faces_in_last_output_tile
                    : number_of_tiles * num_faces_in_output_tile;
#ifndef ARCH_QUASAR
            if constexpr (!is_output_tiled) {
                out_cb.reserve_back(output_faces);
            }
#endif
            // Re-init the fused tilize+reduce for THIS stick/c-block through the compute API rather than
            // hand-issuing individual UNPACK/MATH llk_* calls: tiles_to_reduce changes across c-blocks
            // (e.g. 4 then 2 for 6 tiles / 192c), so UNPACK and MATH must both be re-programmed for the
            // new count.
            tilizeA_B_reduce_init<neginf_srca_maxpool, zero_srca_avgpool, DST_ACCUM_MODE, dense_tiles>(
                curr_in_cb_id, curr_scalar_cb_id, tiles_to_reduce);
            tile_regs_acquire();
            for (uint32_t chunk = 0; chunk < interm_reduction_chunks; chunk++) {
                curr_in_cb.wait_front(1);
                unpack_tilizeA_B_block<neginf_srca_maxpool, true, false, zero_srca_avgpool>(
                    curr_in_cb_id,
                    curr_scalar_cb_id,
                    tiles_to_reduce,
                    0 /*tile idx for Src b is 0 because only 1 tile of constants is loaded*/);
                for (uint32_t math_tile_idx = 0; math_tile_idx < tiles_to_reduce; ++math_tile_idx) {
                    reduce_tile_math<REDUCE_OP, REDUCE_DIM>(math_tile_idx, num_faces_in_input_tile);
                }
                curr_in_cb.pop_front(1);
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (is_output_tiled) {
                // TILED output: accumulate sticks and perform tilization when needed.
                // pre_tilize_cb_id / fast_tilize_cb_id are only emitted under OUTPUT_TILED; even
                // though this branch is discarded by `if constexpr` on the non-tiled build, the
                // compiler still name-looks-up those DFB tokens, so the body must be #ifdef-gated.
#ifdef OUTPUT_TILED
                // The pre_tilize write cursor stays at the stick start until the last c-block pushes the whole stick.
                pack_untilize_dest<max_tiles_per_iter, in_ntiles_c>(pre_tilize_cb_id, 1, c_i);
                if (last_c_block) {
                    pre_tilize_cb.push_back(in_ntiles_c);
                    tilize_stick_counter++;
                    tilize_stick_total++;
                }
                tile_regs_release();

                bool last_tile = num_out_sticks_this_cluster - tilize_stick_total < last_tile_height;
                if (tilize_stick_counter == TILE_HEIGHT || (last_tile && tilize_stick_counter == last_tile_height)) {
                    if (last_tile && last_tile_height != TILE_HEIGHT) {
                        pre_tilize_cb.wait_front(last_tile_height * in_ntiles_c);
                        // Nothing unpacks pre_tilize (fast_tilize unpacks its fast_tilize_cb view), so order
                        // the pop_front below after this wait on Quasar (TEN-4746), as in release_out_pages.
                        dummy_unpack(pre_tilize_cb_id);
                        // Push filler sticks so the CB pointers are correct before calling tilize.
                        pre_tilize_cb.push_back((TILE_HEIGHT - last_tile_height) * in_ntiles_c);
                    }
                    pack_untilize_uninit(pre_tilize_cb_id);

                    unpack_tilizeA_B_uninit(curr_in_cb_id);
                    pack_reconfig_data_format(out_cb_id);

                    // Hand the freshly-written L1 region off to the consumer view of the
                    // multi-format CB. pre_tilize_cb_id was pushed in TILE_HEIGHT*in_ntiles_c
                    // stick-pages (page_size = TILE_WIDTH*nbytes); fast_tilize_cb_id sees the
                    // same bytes as in_ntiles_c full tiles (page_size = tile_size). Both views
                    // advance by the same number of bytes per round so their rd/wr pointers
                    // stay aligned. The producer-view wait_front/pop_front/reserve_back below
                    // continues to drive the producer pointer ledger.
                    // The packer wrote these bytes through pre_tilize_cb, so nothing has packed into
                    // fast_tilize_cb since its reserve_back; on Quasar the push needs a packer op on this
                    // DFB after that wait (TEN-4746).
                    dummy_pack(fast_tilize_cb_id);
                    fast_tilize_cb.push_back(in_ntiles_c);
                    fast_tilize_cb.wait_front(in_ntiles_c);

                    // Quasar tilize_init does not program PACK; retarget from pack-untilize (pre_tilize) to out_cb.
                    pack_init(out_cb_id);
                    fast_tilize_init(fast_tilize_cb_id, in_ntiles_c, out_cb_id);
                    fast_tilize_block(fast_tilize_cb_id, in_ntiles_c, out_cb_id);
                    fast_tilize_uninit(fast_tilize_cb_id, out_cb_id, in_ntiles_c);

                    out_cb.push_back(in_ntiles_c);
                    release_out_pages(out_cb, in_ntiles_c);
                    fast_tilize_cb.pop_front(in_ntiles_c);
                    fast_tilize_cb.reserve_back(in_ntiles_c);
                    pre_tilize_cb.pop_front(TILE_HEIGHT * in_ntiles_c);
                    pre_tilize_cb.reserve_back(TILE_HEIGHT * in_ntiles_c);

                    tilize_stick_counter = 0;

                    // Re-init fused tilize+reduce: tilize_init reprogrammed the FPU (A2D datacopy).
                    tilizeA_B_reduce_init<neginf_srca_maxpool, zero_srca_avgpool, DST_ACCUM_MODE, dense_tiles>(
                        in_cb_id_0, in_scalar_cb_id_0, tiles_to_reduce);
                    if constexpr (is_output_block_format) {
                        pack_reconfig_data_format(pre_tilize_cb_id);
                    }
                    pack_untilize_dest_init<max_tiles_per_iter, in_ntiles_c>(pre_tilize_cb_id);
                }
#endif  // OUTPUT_TILED
            } else {
#if defined(ARCH_QUASAR) && !defined(OUTPUT_TILED)
                // This thread owns output sticks my_thread_id + n * num_threads. out_cb's write index stays at the
                // first of them (nothing is pushed) and block_c_index carries the offset: the stick count need not be a
                // multiple of num_threads, so the sticks cannot all be buffer entries.
                constexpr uint32_t packs_per_stick = out_stick_tiles / out_tiles_per_pack;
                constexpr uint32_t packs_per_c_block = c_block_out_tiles / out_tiles_per_pack;
                const uint32_t first_pack = c_i * packs_per_c_block;
                const uint32_t end_pack = last_c_block ? packs_per_stick : first_pack + packs_per_c_block;
                for (uint32_t pack = first_pack; pack < end_pack; ++pack) {
                    pack_untilize_dest<out_tiles_per_pack, out_stick_tiles>(
                        out_cb_id,
                        1,
                        n * num_threads * packs_per_stick + pack,
                        (pack - first_pack) * out_tiles_per_pack);
                }
                tile_regs_release();
#elif !defined(ARCH_QUASAR)
                // Narrow pack straight into out_cb (already reserved above). Pair the
                // pack-untilize init with a matching width per c-block.
                if (last_c_block) {
                    pack_untilize_dest_init<partial_iter_output_tiles>(out_cb_id);
                    pack_untilize_dest<partial_iter_output_tiles>(out_cb_id, 1, 0);
                } else {
                    pack_untilize_dest_init<max_tiles_per_iter>(out_cb_id);
                    pack_untilize_dest<max_tiles_per_iter>(out_cb_id, 1, 0);
                }
                tile_regs_release();
                out_cb.push_back(output_faces);
                release_out_pages(out_cb, output_faces);
#endif
            }
        }
        if constexpr (!one_scalar_per_core) {
            curr_scalar_cb.pop_front(1);
        }
    }
    if constexpr (one_scalar_per_core) {
        // The single scalar tile was waited once up front and reused for every stick; pop it now so the
        // buffer is left balanced. dummy_unpack orders the pop after the wait on Quasar when no stick was
        // processed (a bare wait_front -> pop_front traps the unpacker).
        dummy_unpack(in_scalar_cb_id_0);
        in_scalar_cb_0.pop_front(1);
    }
}
