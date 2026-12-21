// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter compute (matmul cores). Per step t (transport order, see mrs_schedule.hpp):
//   t = 0       : block = A_rows @ W_cols(t)                     -> cb_send (bf16; this chip starts both chains)
//   1 <= t < G-1: block = A_rows @ W_cols(t) + landed partial     -> cb_send (bf16; relayed one hop on)
//   t = G-1     : block = A_rows @ W_cols(t) + landed partial     -> cb_out  (bf16; this chip's own block)
// The matmul accumulates the K-blocks into one fp32 region of cb_partial with the packer's L1 accumulation (the last
// K-block publishes each column as soon as it is packed); then t = 0 casts it to bf16 (copy helper) and t >= 1 adds
// the neighbour's bf16 partial to it in fp32 DEST (add helper) before the bf16 cast, PASS_BLK tiles per DEST acquire
// as the columns arrive.
//
// RAW LLK (bypasses compute_kernel_lib::matmul_block; Perf 1, measured on one core over a call's 4 steps of
// n = 5,5,5,6 columns, HiFi3 + fp32 DEST: helper 159,065 ns -> this loop 148,427 ns, -6.7%, roofline 143,360 ns;
// whole op 174.4 -> see changelog Perf 1). Two things the helper cannot express here:
//   * matmul_block_k with the Blackhole row MOP (all KB inner steps of a 2x1 subblock in one math call, one MOP per
//     reuse row): the helper issues one matmul_block call per k and has no row-MOP parameter (row MOP alone: -4.4%).
//   * packer L1 accumulation of every K-block into ONE fixed fp32 region at the op's COLUMN-major tile order (MC tiles
//     per column: the East run is the first MC * e tiles, which the transport relies on): the helper's L1-acc modes
//     need either a FIFO that wraps onto the same address each K-block (block size == CB size; n alternates 5 / 6
//     here) or caller_owns_pack_target, which is row-major only. Without them the helper spills / reloads the
//     partial through SrcA between K-blocks (19-bit truncation twice per step); L1 accumulation adds in fp32 and
//     never reloads, so it is also the more precise path (partial rel RMS 5.8e-4 -> 3.1e-4).
// The relay add and the t = 0 cast stay kernel_lib helpers, with block policies (Perf 2 relay_add_fused): PerBlockSize
// wait / pop / reserve / push and block_size 4 (the fp32 DEST half), so the pass acquires DEST once per 4 tiles, and
// each block waits only for its own columns of the partial (the last K-block pushes them one by one), so the pass starts
// while the packer still drains the last column; the output goes out per block and the writer writes the step G-1
// block column by column (its DRAM write overlaps the add). Single core, a call's 4 steps (n = 5,5,5,6): per-tile
// helpers 148,556 ns -> 146,993 ns; whole op (eval harness, same session): 159.49 / 171.28 -> 157.81 / 170.48 us
// fastest / slowest chip. A raw LLK pass measured the same on the fastest chip (146,757 ns single core; 157.73-157.76
// us in op) and is not used.

#include <cstdint>
// Breakdown ablations (mrs_schedule.hpp): MRS_ABLATE_MM stubs the matmul LLK call (packs kept), MRS_ABLATE_ADD the
// eltwise helpers' math (the kernel_lib switch).
#if defined(MRS_ABLATE_ADD)
#define CKL_ELTWISE_CHAIN_SKIP_COMPUTE 1
#endif
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_schedule.hpp"

using namespace compute_kernel_lib;

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t KB = get_compile_time_arg_val(1);
constexpr uint32_t MC = get_compile_time_arg_val(2);
constexpr uint32_t B = get_compile_time_arg_val(3);
constexpr uint32_t H = get_compile_time_arg_val(4);
constexpr uint32_t WN = get_compile_time_arg_val(5);
constexpr uint32_t G = get_compile_time_arg_val(6);
constexpr uint32_t NMAX = get_compile_time_arg_val(7);
constexpr uint32_t cb_a = get_compile_time_arg_val(8);
constexpr uint32_t cb_w = get_compile_time_arg_val(9);
constexpr uint32_t cb_partial = get_compile_time_arg_val(10);
constexpr uint32_t cb_send = get_compile_time_arg_val(11);
constexpr uint32_t cb_landing = get_compile_time_arg_val(12);
constexpr uint32_t cb_out = get_compile_time_arg_val(13);

constexpr uint32_t NKB = Kt / KB;
constexpr uint32_t BLOCK = MC * NMAX;  // one step's fp32 partial region (padded to NMAX columns)
constexpr uint32_t PASS_BLK = 4;       // cast / relay add tiles per DEST acquire (the fp32 DEST half)
static_assert(MC <= 4, "an MC x 1 subblock must fit the fp32 DEST half (4 tiles)");
static_assert(Kt % KB == 0, "K blocks must tile Kt");

#if defined(MRS_ABLATE_MM)
constexpr bool MRS_DO_MM = false;
#else
constexpr bool MRS_DO_MM = true;
#endif

// The half column of a balanced step (mrs_schedule.hpp, MRS_SPLIT_K): hn rows from row h0 of one more frame col, at
// W window position n, packed after the whole columns (partial tiles MC * n + i). It is an rt = hn matmul_block_k
// (the in0 offset h0 * KB selects the A rows), so the MOP is re-initialised around it (row MOP: every call after an
// init must pass the init's ct / rt); each output tile still accumulates the same products in the same k order as in
// the whole column it came from (bit-identical, checked on device). Same raw LLK path as the whole columns (kernel
// head). Measured on the perf case (Perf 2, balanced_extra_col): a step with 5 whole columns + a 1-row half column
// takes 37.4 us vs 33.1 (5 columns) and 40.0 (6 columns): the rt = 1 half costs ~60 cycles per tile-multiply against
// ~46.5 at rt = 2 (the unpack thread's per-k-step cost is no longer shared by two tiles); the re-inits are ~free.
ALWI void set_rt(uint32_t& cur, uint32_t rt) {
    if (cur != rt) {
        ckernel::matmul_block_init<true>(cb_a, cb_w, 0, 1, rt, KB);
        cur = rt;
    }
}

// pushed: tiles of the region the current K-block has already pushed (they moved the write pointer).
ALWI void mm_half(
    const mrs::StepCols& sc, uint32_t in0, uint32_t in1, uint32_t k_steps, uint32_t stride, uint32_t pushed) {
    tile_regs_acquire();
    if constexpr (MRS_DO_MM) {
        ckernel::matmul_block_k<true>(cb_a, cb_w, in0, in1, 0, 0, 1, sc.hn, KB, k_steps, stride);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < sc.hn; ++r) {
        pack_tile<true>(r, cb_partial, sc.n * MC - pushed + r);
    }
    tile_regs_release();
}

// One step's matmul: A rows (MC x Kt) @ W cols (Kt x n, windows padded to NMAX) -> the fp32 partial region, column-
// major (tile c * MC + r). The region is reserved by the caller; every K-block packs onto it with L1 accumulation
// (the first one overwrites); the last one pushes each column (MC tiles) as soon as it is packed (then the half
// column), the caller pushes the padding. A half column runs last in a K-block, or first when the MOP is still set up
// for it (from the previous K-block): one re-init per K-block instead of two.
ALWI void matmul_step(const mrs::StepCols& sc) {
    const uint32_t n = sc.n;
    reconfig_data_format(cb_w, cb_a);  // SrcA <- in1 (W), SrcB <- in0 (A)
    ckernel::matmul_block_init<true>(cb_a, cb_w, 0, 1, MC, KB);
    [[maybe_unused]] uint32_t rt = MC;  // the rows the MOP is set up for
    PACK((pack_reconfig_data_format(cb_partial)));
    for (uint32_t kb = 0; kb < NKB; ++kb) {
        const bool last = kb + 1 == NKB;
        cb_wait_front(cb_a, MC * KB);
        cb_wait_front(cb_w, KB * NMAX);
        PACK((llk_pack_reconfig_l1_acc(kb == 0 ? 0 : 1)));
        bool half_first = false;
        if constexpr (mrs::SPLIT) {
            half_first = sc.hn && rt == sc.hn;
            if (half_first) {
                mm_half(sc, sc.h0 * KB, n, KB, NMAX, 0);
            }
            if (n) {
                set_rt(rt, MC);
            }
        }
        for (uint32_t c = 0; c < n; ++c) {
            tile_regs_acquire();
            if constexpr (MRS_DO_MM) {
                ckernel::matmul_block_k<true>(cb_a, cb_w, 0, c, 0, 0, 1, MC, KB, KB, NMAX);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < MC; ++r) {
                pack_tile<true>(r, cb_partial, last ? r : c * MC + r);  // pushed columns move the write pointer
            }
            tile_regs_release();
            if (last) {
                cb_push_back(cb_partial, MC);
            }
        }
        if constexpr (mrs::SPLIT) {
            if (sc.hn && !half_first) {
                set_rt(rt, sc.hn);
                mm_half(sc, sc.h0 * KB, n, KB, NMAX, last ? n * MC : 0);
            }
            if (sc.hn && last) {
                cb_push_back(cb_partial, sc.hn);  // packed first or last: it sits after the whole columns
            }
        }
        cb_pop_front(cb_a, MC * KB);
        cb_pop_front(cb_w, KB * NMAX);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
}

// Step 0's matmul (the startup): the reader sends step 0's W windows as units of KB x G0 columns (unit-major: tile
// (k, jj) of unit g at g * KB * G0 + k * G0 + jj), each read and multicast on its own, and this loop waits for the unit
// it is about to use instead of a whole window; the first K-block runs as two k-halves, each waiting for its half of A
// window 0 (writer) and of the W units (reader). So the first matmul starts after half a unit, not a whole window
// (Perf 1: first K-block at 6.0 us instead of 13.3 us on the slowest core). Same L1 accumulation and row MOP as
// matmul_step; the k-split is one more fp32 L1-accumulation pass. A half column (window position n) always runs last
// here: step 0 is W-feed bound until window 1's first unit, and running it first would wait for the whole window (its
// unit is the last); the extra MOP re-inits are cheap (measured: ~0 against the rt = 1 matmul itself).
#ifndef MRS_G0
#define MRS_G0 1
#endif
constexpr uint32_t G0 = MRS_G0;
constexpr uint32_t U0 = KB * G0;                   // tiles per step-0 W unit
constexpr uint32_t HK = KB >= 2 ? KB / 2 : 0;      // the first K-block's split point (0: not split)
ALWI void matmul_step0(const mrs::StepCols& sc) {
    constexpr uint32_t NBLK = NKB + (HK ? 1 : 0);
    const uint32_t n = sc.n;
    const uint32_t units = (mrs::wcols_of(sc) + G0 - 1) / G0;
    reconfig_data_format(cb_w, cb_a);
    ckernel::matmul_block_init<true>(cb_a, cb_w, 0, 1, MC, KB);
    [[maybe_unused]] uint32_t rt = MC;
    PACK((pack_reconfig_data_format(cb_partial)));
    for (uint32_t b = 0; b < NBLK; ++b) {
        const bool last = b + 1 == NBLK;
        const bool split = HK && b < 2;  // a k-half of window 0
        const uint32_t k0 = split && b == 1 ? HK : 0;
        const uint32_t kn = split ? (b == 0 ? HK : KB - HK) : KB;
        // W of this window pushed so far once unit g is in: whole units, or (split) all first halves, then the
        // second halves
        const auto need = [&](uint32_t g) -> uint32_t {
            return !split ? (g + 1) * U0 : b == 0 ? (g + 1) * HK * G0 : units * HK * G0 + (g + 1) * (KB - HK) * G0;
        };
        [[maybe_unused]] const auto half = [&]() {
            const uint32_t g = n / G0;
            cb_wait_front(cb_w, need(g));
            mm_half(sc, sc.h0 * KB + k0, g * U0 + k0 * G0 + n % G0, kn, G0, last ? n * MC : 0);
        };
        cb_wait_front(cb_a, split && b == 0 ? MC * HK : MC * KB);
        PACK((llk_pack_reconfig_l1_acc(b == 0 ? 0 : 1)));
        if constexpr (mrs::SPLIT) {
            if (n) {
                set_rt(rt, MC);
            }
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t g = j / G0;
            const uint32_t jj = j % G0;
            if (jj == 0) {
                cb_wait_front(cb_w, need(g));
            }
            tile_regs_acquire();
            if constexpr (MRS_DO_MM) {
                ckernel::matmul_block_k<true>(cb_a, cb_w, k0, g * U0 + k0 * G0 + jj, 0, 0, 1, MC, KB, kn, G0);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < MC; ++r) {
                pack_tile<true>(r, cb_partial, last ? r : j * MC + r);  // pushed columns move the write pointer
            }
            tile_regs_release();
            if (last) {
                cb_push_back(cb_partial, MC);
            }
        }
        if constexpr (mrs::SPLIT) {
            if (sc.hn) {
                set_rt(rt, sc.hn);
                half();
                if (last) {
                    cb_push_back(cb_partial, sc.hn);
                }
            }
        }
        if (!(split && b == 0)) {
            cb_pop_front(cb_a, MC * KB);
            cb_wait_front(cb_w, KB * NMAX);  // the window's pad units, pushed right after its last real unit
            cb_pop_front(cb_w, KB * NMAX);
        }
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
}

void kernel_main() {
    const uint32_t wk = get_arg_val<uint32_t>(0);  // column-worker index

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_w, cb_send);
    DataflowBuffer partial(cb_partial), landing(cb_landing), send(cb_send), out(cb_out);

    constexpr auto P_IN = input(cb_partial, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
    constexpr auto L_IN = input(cb_landing, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
    constexpr auto SEND_OUT = output(cb_send, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize);
    constexpr auto OUT_OUT = output(cb_out, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize);

    for (uint32_t t = 0; t < G; ++t) {
        const mrs::StepCols sc = mrs::step_cols(wk, t, B, H, WN);
        const uint32_t used = mrs::tiles_of(sc, MC);
        {
            MaybeDeviceZoneScope("MM");
            cb_reserve_back(cb_partial, BLOCK);
            if (t == 0) {
                matmul_step0(sc);
            } else {
                matmul_step(sc);
            }
            if (used < BLOCK) {
                cb_push_back(cb_partial, BLOCK - used);  // the padding (the columns went out one by one)
            }
        }
        const auto shape = IterationShape::tiles(used).block_size(PASS_BLK);
        if (t == 0) {
            MaybeDeviceZoneScope("ADD");
            copy<P_IN, SEND_OUT>(shape, partial, send);
        } else {
#if defined(MRS_ZONES)
            {
                // The landed partial (unpack thread): the transport's exposed wait, split from the add itself.
                MaybeDeviceZoneScope("ADD-WAIT");
                cb_wait_front(cb_landing, used);
            }
#endif
            MaybeDeviceZoneScope("ADD");
            if (t + 1 < G) {
                add<P_IN, L_IN, SEND_OUT>(shape, partial, landing, send);
            } else {
                add<P_IN, L_IN, OUT_OUT>(shape, partial, landing, out);
            }
        }
        if (used < BLOCK) {  // the padding columns: every step's partial starts at the same address
            cb_wait_front(cb_partial, BLOCK - used);
            cb_pop_front(cb_partial, BLOCK - used);
        }
    }
}
