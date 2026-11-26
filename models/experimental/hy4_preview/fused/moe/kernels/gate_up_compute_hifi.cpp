// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gate_up_compute.cpp with its matmul through hifi_mm (RoutedExperts(fidelity=...), fused/moe/program.py): the pass
// schedule is a parameter and the split accumulators are added in FP32 (hifi_mm_merge) instead of through custom_mm's
// finalize, which cuts the second one to BF16. Arguments, buffers and the packed tiles are those of the original
// (where the text below says custom_mm, LoFi, read hifi_mm at the schedule of the defines).
//
// Gate|up partial sums of the Hy4 decode MoE program (TRISC) (fused/moe/program.py).
//
// One item = the K range of one (expert, pair of gate / up tile columns) this core's DRAM bank holds: item_blocks
// blocks of kb K tiles, K-major, [gate tile, up tile] per K tile. x is the 8 token rows as [ROWS, 32] BF16 tiles
// (resident for the whole program). Per item: DST 0 = x[K range] . gate, DST 1 = x[K range] . up (custom_mm, LoFi,
// FP32 accumulation), packed as two FP32 [ROWS, 32] tiles for the unit's finisher core.
//
// With PLAIN_TERMS = 2 the item of a plain slot is followed by its second BFP4 term (the same K range again),
// accumulated into the same partial sums.
//
// The core's bank and index are its sync words (moe_common.hpp CFG_*).
// compile-time args: [cb_x, cb_w, cb_out, x_tiles, kb, item_blocks, pb, S, piece_k, modulus]
// defines: HY4_FID_PASSES, HY4_FID_STEP: hifi_mm's pass schedule (fused/fidelity/kernels/hifi_mm.h; 2 and 2 = the
//          multiplier's phases 0 and 2, which take a BFP4 weight and a BF16 row operand whole)

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "moe_common.hpp"
#include "models/experimental/hy4_preview/fused/fidelity/kernels/hifi_mm.h"

#ifndef HY4_FID_PASSES
#define HY4_FID_PASSES 2
#endif
#ifndef HY4_FID_STEP
#define HY4_FID_STEP 2
#endif

#ifndef PLAIN_TERMS
#define PLAIN_TERMS 1
#endif

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    constexpr uint32_t S = get_compile_time_arg_val(7);
    constexpr uint32_t piece_k = get_compile_time_arg_val(8);
    // the first K tile of this core's items: its bank's K range of a pair
    const uint32_t k0 = (hy4moe::cfg(hy4moe::CFG_BANK) % S) * piece_k;
#if PLAIN_TERMS > 1
    const uint32_t residue = hy4moe::cfg(hy4moe::CFG_INDEX);
    constexpr uint32_t modulus = get_compile_time_arg_val(9);
    constexpr uint32_t pb = get_compile_time_arg_val(6);
#endif

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t x_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t kb = get_compile_time_arg_val(4);
    constexpr uint32_t item_blocks = get_compile_time_arg_val(5);
    constexpr uint32_t ct = 2;

    constexpr bool transpose = false;
#ifdef HY4_GATE_UP_SHARED  // layout.py order "shared": a block is [kb gate tiles][kb up tiles] (stream_reader.cpp)
    constexpr bool read_transposed = true;
#else
    constexpr bool read_transposed = false;
#endif
#if ROWS == 16
    // 16 token rows (program.py rows=16): x and the partial sums are [16, 32] tiles through hifi_mm16 (8 MVMULs per K
    // tile, output tile and pass on the same weight tile; a whole 32-row DEST slot per output tile, no split
    // accumulators, nothing to merge): one pass over the weights for the 16 rows.
    constexpr auto dest_layout = CustomMmDestLayout::Dense;
    constexpr uint32_t passes = HY4_FID_PASSES;
    static_assert(!transpose, "hifi_mm16 has no transposed in1");
    hifi_mm16_block_init<passes, HY4_FID_STEP, dest_layout>(cb_x, cb_w, cb_out, ct);
#else
    constexpr auto dest_layout = CustomMmDestLayout::DefaultSplitAcc;
    constexpr uint32_t passes = HY4_FID_PASSES;
    hifi_mm_block_init<passes, HY4_FID_STEP, transpose, dest_layout>(cb_x, cb_w, cb_out, ct);
    hifi_mm_merge_init();
#endif

    uint32_t n_items = 0;
    UNPACK(n_items = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(n_items = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(n_items = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    [[maybe_unused]] uint32_t first_plain = 0;  // slots from here on have PLAIN_TERMS terms
    UNPACK(first_plain = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(first_plain = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(first_plain = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));

    if (n_items > 0) {
        cb_wait_front(cb_x, x_tiles);
    }
    for (uint32_t it = 0; it < n_items; ++it) {
        tile_regs_acquire();
#if PLAIN_TERMS > 1
        const uint32_t n_blocks =
            (residue + it * modulus) / pb >= first_plain ? PLAIN_TERMS * item_blocks : item_blocks;
#else
        constexpr uint32_t n_blocks = item_blocks;
#endif
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t blk = b % item_blocks;  // a plain slot's second term covers the same K range again
            cb_wait_front(cb_w, kb * ct);
#ifndef HY4_NO_MATH
#if ROWS == 16
            hifi_mm16_block<dest_layout, read_transposed>(cb_x, cb_w, k0 + blk * kb, 0, 0, kb, ct);
#else
            hifi_mm_block<passes, dest_layout, false, read_transposed>(cb_x, cb_w, k0 + blk * kb, 0, 0, kb, ct);
#endif
#endif
            cb_pop_front(cb_w, kb * ct);
        }
#if !defined(HY4_NO_MATH) && ROWS != 16
        hifi_mm_merge<ct, dest_layout>();  // the FP32 partials go out as they are
#endif
        tile_regs_commit();
        cb_reserve_back(cb_out, ct);
        tile_regs_wait();
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, ct);
    }
    hifi_mm_block_uninit<dest_layout>(cb_out);
}
