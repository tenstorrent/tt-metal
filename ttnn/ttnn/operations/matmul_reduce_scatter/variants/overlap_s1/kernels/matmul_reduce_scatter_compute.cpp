// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST, half sync (subblocks of at most 4 tiles).
//
// Per entry (one bm x bn sub-block of one piece, all of K):
//   matmul_piece: raw-LLK K-blocked matmul (below) with packer L1 accumulation into ONE fp32 slot of cb_partial
//     (TileRowMajor: the slot holds the bm x bn tiles row-major, the layout the port sends and the writer stores).
//   finish_piece: the fp32 partial plus the arriving partial(s) of the same piece (bf16, from the neighbour(s)),
//     added in fp32 DEST, packed bf16 into cb_finished:
//       chain start           -> copy(partial)
//       relay / one arrival   -> add(partial, arrival)
//       owner with two (line) -> partial + arrival_e, then + arrival_w by DEST reuse
//
// The matmul leaves the packer's L1 accumulation on after the last K-block; the finish must pack plainly, so it is
// switched off between the two (a packer state reset).
//
// entry0_a_interleave (head = 2): the first two entries of a half use the same resident A panel (scatter -1: every
// piece holds every A row), so their matmuls run K-block interleaved in a static host order (CT bits: 0 = entry 0's
// next K-block, 1 = entry 1's): entry 0 takes each A window as the entry-0 A load lands it and entry 1's blocks fill
// the gaps, so the A load runs under two entries of matmul. Entry 1 packs into its own fp32 slot (cb_partial2); each
// entry's K-blocks stay in order (bit-identical sums). A is waited for cumulatively (window b at tile offset b * bm *
// kb of the untouched panel) and the panel popped once after the head; entry 0 is finished (and handed over) right
// after its last block, before entry 1's remaining blocks.
//
// RAW LLK — matmul_piece bypasses compute_kernel_lib::matmul_block (capability): the helper issues one
// ckernel::matmul_block per inner-dim step with the per-tile MOP, so every output tile of every step pays a DEST offset
// write and a MOP launch (and every step the throttle check). It has no row-MOP init and no K-batched call. Here each
// (K-block, subblock) is ONE ckernel::matmul_block_k call with the Blackhole row MOP (a subblock row is one MOP; with
// one row, the DEST offset is written once and the kb MOP runs go back to back): the same MVMULs in the same order,
// bit-identical output, the helper's loop order (K-block outer, subblock inner, packer L1 acc per K-block into the
// slot). Measured (matmul_rowmop bench, one core, per entry): 6.5-7% faster on the bucket's blocks, 3-7% on every
// other plan of LOOSE_CASES. Off Blackhole the row MOP is off and the same loop runs the per-tile MOP.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "api/debug/kernel_profiler.hpp"
// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act_window = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight_window = get_compile_time_arg_val(1);
constexpr uint32_t cb_partial = get_compile_time_arg_val(2);
constexpr uint32_t cb_finished = get_compile_time_arg_val(3);
constexpr uint32_t cb_arrival_e = get_compile_time_arg_val(4);
constexpr uint32_t cb_arrival_w = get_compile_time_arg_val(5);
constexpr uint32_t bm = get_compile_time_arg_val(6);
constexpr uint32_t bn = get_compile_time_arg_val(7);
constexpr uint32_t sb_h = get_compile_time_arg_val(8);
constexpr uint32_t sb_w = get_compile_time_arg_val(9);
constexpr uint32_t kb = get_compile_time_arg_val(10);
constexpr uint32_t nkb = get_compile_time_arg_val(11);
constexpr uint32_t P = get_compile_time_arg_val(12);
constexpr uint32_t num_entries = get_compile_time_arg_val(13);
constexpr uint32_t cb_partial2 = get_compile_time_arg_val(14);  // entry 1's slot (head = 2)
constexpr uint32_t head = get_compile_time_arg_val(15);         // entries interleaved at the start (1: none)
constexpr uint32_t head_words[8] = {
    get_compile_time_arg_val(16),
    get_compile_time_arg_val(17),
    get_compile_time_arg_val(18),
    get_compile_time_arg_val(19),
    get_compile_time_arg_val(20),
    get_compile_time_arg_val(21),
    get_compile_time_arg_val(22),
    get_compile_time_arg_val(23)};
static_assert(head == 1 || (head == 2 && 2 * nkb <= 256), "head order: up to 256 K-block steps");
static_assert(bm % sb_h == 0 && bn % sb_w == 0, "subblock must divide the block");
static_assert(P == bm * bn, "slot = block");

constexpr uint32_t ROLE_START = 0;

#ifdef ARCH_BLACKHOLE
constexpr bool kRowMop = true;
#else
constexpr bool kRowMop = false;
#endif

// The matmul's unpack / math / pack configuration (after a finish, which reconfigures all three).
ALWI void mm_init() {
    reconfig_data_format(cb_weight_window, cb_act_window);  // matmul: srcA = in1 (W), srcB = in0 (A)
    PACK((pack_reconfig_data_format(cb_partial)));          // cb_partial2 has the same format (fp32)
    ckernel::matmul_block_init<kRowMop>(cb_act_window, cb_weight_window, false, sb_w, sb_h, kb);
}

// One K-block of one entry: the A window at tile offset a_off from the act front, the W window at the weight front,
// per subblock one matmul_block_k into half-sync DEST, packed to its row-major position of cb_out's reserved slot.
template <uint32_t cb_out>
ALWI void mm_block(uint32_t a_off) {
    for (uint32_t sr = 0; sr < bm / sb_h; ++sr) {
        for (uint32_t sc = 0; sc < bn / sb_w; ++sc) {
            tile_regs_acquire();
#ifndef SKIP_COMPUTE  // MRS_ABL=nomm: the payload goes, the waits, packs and L1-acc switches stay
            ckernel::matmul_block_k<kRowMop>(
                cb_act_window, cb_weight_window, a_off + sr * sb_h * kb, sc * sb_w, 0, false, sb_w, sb_h, kb, kb, bn);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < sb_h; ++r) {
                for (uint32_t c = 0; c < sb_w; ++c) {
                    pack_tile<true>(r * sb_w + c, cb_out, (sr * sb_h + r) * bn + sc * sb_w + c);
                }
            }
            tile_regs_release();
        }
    }
}

// matmul_piece: all K of the core's bm x bn block, packed fp32 with packer L1 accumulation into the reserved slot of
// cb_partial (TileRowMajor). K-block outer: wait the A / W windows, one mm_block (the first K-block overwrites, the
// rest accumulate), pop the windows. The packer format is set once per piece and the L1-acc switch only where it
// changes.
ALWI void matmul_piece() {
    constexpr uint32_t a_blk = bm * kb;
    constexpr uint32_t w_blk = kb * bn;
    mm_init();
    for (uint32_t b = 0; b < nkb; ++b) {
        cb_wait_front(cb_act_window, a_blk);
        cb_wait_front(cb_weight_window, w_blk);
        if (b < 2) {
            PACK((llk_pack_reconfig_l1_acc(b)));
        }
        mm_block<cb_partial>(0);
        cb_pop_front(cb_act_window, a_blk);
        cb_pop_front(cb_weight_window, w_blk);
    }
}

ALWI uint32_t head_bit(uint32_t s) { return (head_words[s >> 5] >> (s & 31)) & 1; }

// finish_piece of the entry whose fp32 partial is in cb_part: the arrival waits and the slot wait each in its own zone
// (so CMP-FINISH is the add alone; the helpers' own waits then return at once), then copy / add / add + add.
template <uint32_t cb_part, class Buf>
ALWI void finish(uint32_t word, Buf& part_buf, Buf& finished_buf, Buf& arr_e_buf, Buf& arr_w_buf) {
    using namespace ckl;
    constexpr auto slot = IterationShape::tiles(P);
    const uint32_t role = word & 0x3;
    const uint32_t arr_mask = (word >> 4) & 0x3;
    if (role != ROLE_START && (arr_mask & 1)) {
        MaybeDeviceZoneScope("CMP-ARR-WAIT");
        cb_wait_front(cb_arrival_e, P);
    }
    if (role != ROLE_START && (arr_mask & 2)) {
        MaybeDeviceZoneScope("CMP-ARR-WAIT");
        cb_wait_front(cb_arrival_w, P);
    }
    {
        MaybeDeviceZoneScope("CMP-SLOT-WAIT");
        cb_reserve_back(cb_finished, P);
    }
    {
        MaybeDeviceZoneScope("CMP-FINISH");
        if (role == ROLE_START || arr_mask == 0) {
            copy<input(cb_part), output(cb_finished)>(slot, part_buf, finished_buf);
        } else if (arr_mask == 1) {
            add<input(cb_part), input(cb_arrival_e), output(cb_finished)>(slot, part_buf, arr_e_buf, finished_buf);
        } else if (arr_mask == 2) {
            add<input(cb_part), input(cb_arrival_w), output(cb_finished)>(slot, part_buf, arr_w_buf, finished_buf);
        } else {
            eltwise_chain(
                slot,
                BinaryFpu<BinaryFpuOp::Add, input(cb_part), input(cb_arrival_e)>{part_buf, arr_e_buf},
                DestReuseBinary<BinaryFpuOp::Add, input(cb_arrival_w), DestReuseType::DEST_TO_SRCA>{arr_w_buf},
                PackTile<output(cb_finished)>{finished_buf});
        }
    }
}

// entries 0 and 1, K-block interleaved in the host's order; entry 0 finished right after its last block. Not inlined:
// the steady loop of kernel_main keeps its own code layout (measured with the head in the baseline order, glm53
// packed4: +0.4% inlined, 0.0% not inlined).
template <class Buf>
__attribute__((noinline)) void head_pair(
    uint32_t half, Buf& partial_buf, Buf& partial2_buf, Buf& finished_buf, Buf& arr_e_buf, Buf& arr_w_buf) {
    using namespace ckl;
    auto word_of = [&](uint32_t e) { return get_common_arg_val<uint32_t>(half * num_entries + e); };
    constexpr uint32_t a_blk = bm * kb;
    constexpr uint32_t w_blk = kb * bn;
    partial_buf.reserve_back(P);
    partial2_buf.reserve_back(P);
    mm_init();
    uint32_t nb[2] = {0, 0};
    uint32_t a_have = 0;  // A windows waited for (cumulative: nothing of the panel is popped in the head)
    uint32_t acc = 2;     // packer L1-acc state (2: unknown)
    for (uint32_t s = 0; s < 2 * nkb; ++s) {
        const uint32_t e = head_bit(s);
        const uint32_t b = nb[e]++;
        {
            MaybeDeviceZoneScope("CMP-HEAD");
            if (b + 1 > a_have) {
                a_have = b + 1;
                cb_wait_front(cb_act_window, a_have * a_blk);
            }
            cb_wait_front(cb_weight_window, w_blk);
            const uint32_t want = b > 0 ? 1 : 0;
            if (want != acc) {
                PACK((llk_pack_reconfig_l1_acc(want)));
                acc = want;
            }
            if (e) {
                mm_block<cb_partial2>(b * a_blk);
            } else {
                mm_block<cb_partial>(b * a_blk);
            }
            cb_pop_front(cb_weight_window, w_blk);
        }
        if (b == nkb - 1) {
            if (e) {
                cb_pop_front(cb_act_window, nkb * a_blk);  // the whole panel: the writer re-pushes it for entry 2
                partial2_buf.push_back(P);
            } else {
                partial_buf.push_back(P);
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
            if (e) {
                finish<cb_partial2>(word_of(1), partial2_buf, finished_buf, arr_e_buf, arr_w_buf);
            } else {
                finish<cb_partial>(word_of(0), partial_buf, finished_buf, arr_e_buf, arr_w_buf);
            }
            if (s + 1 < 2 * nkb) {
                mm_init();
                acc = 2;
            }
        }
    }
}

void kernel_main() {
    using namespace ckl;
    const uint32_t half = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_window, cb_weight_window, cb_partial);

    DataflowBuffer partial_buf(cb_partial), partial2_buf(cb_partial2);
    DataflowBuffer finished_buf(cb_finished), arr_e_buf(cb_arrival_e), arr_w_buf(cb_arrival_w);
    auto word_of = [&](uint32_t e) { return get_common_arg_val<uint32_t>(half * num_entries + e); };

    if constexpr (head == 2) {
        head_pair(half, partial_buf, partial2_buf, finished_buf, arr_e_buf, arr_w_buf);
    }

    for (uint32_t e = head == 2 ? 2 : 0; e < num_entries; ++e) {
        {
            MaybeDeviceZoneScope("CMP-MATMUL");
            partial_buf.reserve_back(P);
            matmul_piece();
            partial_buf.push_back(P);
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
        finish<cb_partial>(word_of(e), partial_buf, finished_buf, arr_e_buf, arr_w_buf);
    }
}
