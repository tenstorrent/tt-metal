// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Max / avg pool on the 2.0 compute API (Quasar): ResNet's stem 3x3 max_pool2d and final global avg_pool2d.
//
// Per output stick, per channel block: the window's row-major sticks (one in_cb entry per chunk of at most
// max_sticks_for_reduction sticks, rows past the window holding the pool identity) are tilized on unpack and
// column-reduced with the scaler (MAX: 1.0, AVG: 1 / window) into Dest, chunk after chunk. The result row is the
// output stick's channel slice: the reduce lays it out in Dest as tiles of one row (dense_tiles) and the untilize
// packs those (output tiles of one row, RowOf):
//   - row-major output: into the stick's row of this node's shard of the output tensor (a LocalTensorAccessor).
//   - row-major output, STICK_SCRATCH (a stick that is not a whole number of tiles wide; the untilize writes whole
//     tiles): into the stick's scratch entry, which the DM reader copies into the output shard.
//   - TILE output: into stick row `row` of this thread's tile row of the pre_tilize scratchpad. After 32 sticks (or
//     the last stick) the tile row is tilized into this node's shard of the output tensor (a LocalTensorAccessor).
//     Only this kernel touches the two, so there is no DFB: the compute semaphore `packed` (capacity 1, one per
//     engine) orders the PACK thread's untilize writes before the UNPACK thread's tilize read, and that read before
//     the next tile row's writes.
// Threads (engines): the reader deals the node's output sticks to the compute threads, one stick at a time for
// row-major output and one tile row (32 sticks) at a time for TILE output, so thread t owns output tile rows
// t, t + T, ...

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack_untilize.h"
#include "api/compute/experimental/2_0/reduce.h"
#include "api/compute/experimental/2_0/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/semaphore.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

// The untilize target seen as tiles of one row (1x32), the shape the dense reduce leaves in Dest; a tile index counts
// stick rows of one tile width.
template <const auto& Token>
using RowOf = ex::LLKOperand<get_dataformat(Token), ckernel::TensorShape{1, 16, 1, 2}>;

// in_cb, the per-stick scaler and scratch entries hold several contiguous tiles (a channel block, a full tile of the
// 1x16 scaler face, a whole stick) on rings STRIDED over the compute threads. front()/back() cannot name such an
// entry: an operand
// has one tile stride, and the ring's stride counts entries. So name the entry at the cursor by its L1 address
// ({addr, 0, 1}) on the thread that uses it, and init after the wait / reserve so the init's buffer descriptor sits on
// that entry.
template <typename Op, typename Dfb>
Op front_entry(const Dfb& dfb) {
#ifdef UCK_CHLKC_UNPACK
    return Op{dfb.get_read_ptr()};
#else
    return Op{0};
#endif
}
template <typename Op, typename Dfb>
Op back_entry(const Dfb& dfb) {
#ifdef UCK_CHLKC_PACK
    return Op{dfb.get_write_ptr()};
#else
    return Op{0};
#endif
}

void kernel_main() {
    constexpr std::uint32_t in_ntiles_c = get_arg(args::in_ntiles_c);
    constexpr std::uint32_t window_size_hw = get_arg(args::window_size_hw);
    constexpr std::uint32_t max_out_sticks_per_core = get_arg(args::max_out_sticks_per_core);
    constexpr std::uint32_t in_nblocks_c = get_arg(args::in_nblocks_c);
    constexpr std::uint32_t max_sticks_for_reduction = get_arg(args::max_sticks_for_reduction);
    // The host resolves the Dest capacity and equal-width channel blocks into this value.
    constexpr std::uint32_t MAX_TILES = get_arg(args::max_tiles_per_reduction);
    constexpr std::uint32_t BLK = in_ntiles_c < MAX_TILES ? in_ntiles_c : MAX_TILES;  // tiles per channel block
    constexpr std::uint32_t CHUNKS = (window_size_hw + max_sticks_for_reduction - 1) / max_sticks_for_reduction;
    static_assert(BLK * in_nblocks_c == in_ntiles_c, "pool: channel blocks must all be the same width");
    static_assert(REDUCE_OP == PoolType::MAX || REDUCE_OP == PoolType::AVG, "pool: MAX or AVG only");

    using In = LLKOperandFrom<dfb::in_cb_0>;
    DataflowBuffer in(dfb::in_cb_0);
#ifdef HAS_CONFIG
    // A scaler per stick: the reader pushes one entry for each.
    using Sc = LLKOperandFrom<dfb::in_scalar_cb_0>;
    DataflowBuffer scal(dfb::in_scalar_cb_0);
    auto sc = [&]() { return front_entry<Sc>(scal); };
#else
    // One scaler for every stick: a 16-value face in a scratchpad that only this kernel touches. Each thread's unpack
    // thread writes the same values before its first reduce.
    using Sc = LLKOperandFrom<scratch::scalar>;
    Scratchpad<std::uint16_t> scalar_pad(scratch::scalar);
#ifdef UCK_CHLKC_UNPACK
    for (std::uint32_t i = 0; i < 16; ++i) {
        scalar_pad[i] = get_arg(args::bf16_scalar) >> 16;
    }
    asm volatile("fence" ::: "memory");  // the stores land before the unpacker reads them
#endif
    auto sc = [&]() { return scalar_pad.operand<Sc>(); };
#endif
#ifdef OUTPUT_TILED
    // The untilize target: one tile row per thread, packed a stick row at a time (Pk) and read back by the tilize as
    // 32x32 tiles (Til).
    using Pk = RowOf<scratch::pre_tilize>;
    using Til = LLKOperandFrom<scratch::pre_tilize>;
    using Out = LLKOperandFrom<tensor::output>;
    const Scratchpad<std::uint16_t> pre_tilize(scratch::pre_tilize);
    const Pk pk = pre_tilize.operand<Pk>();
    const Til til = pre_tilize.operand<Til>();
    const Out out = LocalTensorAccessor<std::uint16_t>(tensor::output).operand<Out>();
    Semaphore packed(sem::packed);
    std::uint32_t out_tile = get_my_thread_id() * in_ntiles_c;  // first output tile of the current tile row
#elif defined(STICK_SCRATCH)
    // Missing in the 2.0 untilize: a last tile narrower than 32 datums (the Quasar narrow_row narrows every tile of the
    // row to one face; there are no partial rows).
    // Whole tiles packed straight into the shard would run past such a stick, so it takes this detour.
    using Pk = LLKOperandFrom<dfb::scratch_cb_0>;
    DataflowBuffer stick_cb(dfb::scratch_cb_0);  // one stick row of whole tiles per entry
#else
    using Pk = RowOf<tensor::output>;
    const Pk pk = LocalTensorAccessor<std::uint16_t>(tensor::output).operand<Pk>();
#endif
    auto pk_back = [&]() {
#ifdef STICK_SCRATCH
        return back_entry<Pk>(stick_cb);
#else
        return pk;
#endif
    };

    ckernel::compute_kernel_hw_startup(front_entry<In>(in), sc(), pk_back());

    // This thread's share of the node's sticks: every T-th stick, or every T-th run of 32 for TILE output (the last
    // run may be short).
    const std::uint32_t sticks_this_cluster =
        max_out_sticks_per_core ? max_out_sticks_per_core : get_arg(args::out_nhw_this_core);
    const std::uint32_t num_threads = get_num_threads();
#ifdef OUTPUT_TILED
    constexpr std::uint32_t DEAL = 32;
#else
    constexpr std::uint32_t DEAL = 1;
#endif
    const std::uint32_t runs = sticks_this_cluster / DEAL;  // full runs; run r goes to thread r % T
    const std::uint32_t sticks =
        DEAL * (runs / num_threads + (get_my_thread_id() < runs % num_threads ? 1u : 0u)) +
        (get_my_thread_id() == runs % num_threads ? sticks_this_cluster % DEAL : 0u);

    std::uint32_t row = 0;  // TILE output: stick row within the current tile row
    for (std::uint32_t n = 0; n < sticks; ++n) {
#ifdef HAS_CONFIG
        scal.wait_front(1);
#endif
        // The stick's row in the untilize target.
#ifdef OUTPUT_TILED
        if (row == 0) {
            PACK((packed.wait_not_full()));  // the tilize has read the previous tile row
        }
        const std::uint32_t pk_stick = 32 * get_my_thread_id() + row;
#elif defined(STICK_SCRATCH)
        stick_cb.reserve_back(1);
        constexpr std::uint32_t pk_stick = 0;
#else
        const std::uint32_t pk_stick = n * num_threads + get_my_thread_id();  // stick k goes to thread k % T
#endif
        for (std::uint32_t c = 0; c < in_nblocks_c; ++c) {
            ckernel::tile_regs_acquire();
            for (std::uint32_t chunk = 0; chunk < CHUNKS; ++chunk) {
                in.wait_front(1);
                ex::reduce_tilize_init<REDUCE_OP, BLK, true /*dense_tiles*/>(front_entry<In>(in), sc());
                ex::reduce_tilize_block<REDUCE_OP, BLK>(front_entry<In>(in), sc(), 0, 0);
                in.pop_front(1);
            }
            ckernel::tile_regs_commit();
            ckernel::tile_regs_wait();
            ex::pack_untilize_dest_init<BLK, in_ntiles_c>(pk_back());
            ex::pack_untilize_dest_block<BLK, in_ntiles_c>(
                pk_back(), c, 0, pk_stick * in_ntiles_c /*output_tile_index*/);
            ckernel::tile_regs_release();
        }
#ifdef OUTPUT_TILED
        if (++row == 32 || n == sticks - 1) {  // 32 sticks fill a tile row
            // Tilize this thread's tile row of the scratchpad into the output shard.
            PACK((packed.up(1)));  // the tile row's sticks are packed
            UNPACK((packed.wait_min(1)));
            ex::tilize_init<in_ntiles_c>(til, out);
            ex::tilize_block<in_ntiles_c>(til, out, get_my_thread_id() * in_ntiles_c, out_tile);
            UNPACK((packed.down(1)));  // after the tilize's unpack
            out_tile += num_threads * in_ntiles_c;
            row = 0;
        }
#elif defined(STICK_SCRATCH)
        stick_cb.push_back(1);  // the DM reader copies the stick into the output shard
#endif
#ifdef HAS_CONFIG
        scal.pop_front(1);
#endif
    }
}
