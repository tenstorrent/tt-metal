// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST, half sync (subblocks of at most 4 tiles).
//
// Two paths, chosen on the host (fin_mode(), compile-time arg 15):
// fin_mode 1, every block that is ONE DEST subblock (bm x bn <= 4 tiles) at HiFi2 or more (Perf 1, latency bucket,
//   dest_finish): per entry the whole K accumulates in fp32 DEST under one acquire, the arrival(s) are added in DEST by
//   the matmul itself (DEST += I x arrival) and the entry is packed bf16 once into cb_finished (dest_entry() below, raw
//   LLK; its comment carries the measured justification).
// fin_mode 0, the exceptions: a block of several subblocks (half-sync fp32 DEST holds 4 tiles; the subblock-outer
//   alternative measured +4.7 us on glm53_qkv_a_rows) and LoFi (I x arrival is not exact there). Per entry:
//   matmul_piece: compute_kernel_lib::matmul_block with packer L1 accumulation into ONE caller-owned fp32 slot of
//     cb_partial (Interm target, TileRowMajor: the slot holds the bm x bn tiles row-major, the layout the port sends
//     and the writer stores).
//   finish_piece: the fp32 partial plus the arriving partial(s) of the same piece (bf16, from the neighbour(s)),
//     added in fp32 DEST, packed bf16 into cb_finished:
//       chain start           -> copy(partial)
//       relay / one arrival   -> add(partial, arrival)
//       owner with two (line) -> partial + arrival_e, then + arrival_w by DEST reuse
//
// The helper leaves the packer's L1 accumulation on after the last K-block of an Interm target; the finish must pack
// plainly, so it is switched off between the two (the only raw call of fin_mode 0, a packer state reset).

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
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
constexpr uint32_t cb_ident = get_compile_time_arg_val(14);  // one bf16 identity tile (reader-made), fin_mode 1
// 0: packer L1 accumulation of every K-block into the fp32 slot, then a separate finish (copy / add helpers).
// 1 (the block is one subblock, fidelity HiFi2 or more; host rule fin_mode()): DEST-resident K: every K-block
//    accumulates in fp32 DEST under one acquire, the arrival(s) are added in DEST by the matmul itself
//    (DEST += I x arrival), one bf16 pack straight into cb_finished.
constexpr uint32_t fin_mode = get_compile_time_arg_val(15);
static_assert(bm % sb_h == 0 && bn % sb_w == 0, "subblock must divide the block");
static_assert(P == bm * bn, "slot = block");
static_assert(fin_mode == 0 || (sb_h == bm && sb_w == bn), "fin_mode 1: the whole block is one DEST subblock");
constexpr uint32_t act_win = bm * kb, wgt_win = kb * bn;

constexpr uint32_t ROLE_START = 0;

// fin_mode 1 (perf: dest_finish). Raw LLK: bypasses compute_kernel_lib::matmul_block (it ends every K-block in a pack:
// packer L1 accumulation into the fp32 slot, so the partial makes an fp32 L1 round trip per entry; it cannot hold one
// DEST acquire across K-blocks) and the copy / add / eltwise_chain finish helpers (their add re-inits the unpacker and
// math for an eltwise op, reconfigures srcA to fp32 and unpacks the fp32 partial again, then the next entry re-inits
// the matmul). Here the arrival is added by the matmul MOP already programmed: in0 = a bf16 identity tile (srcB),
// in1 = the arrival (srcA). bf16 has 8 significant bits; srcA's two fidelity phases of HiFi2 and up cover them, so
// I x arrival is exact and lands on the fp32 DEST partial (the helper path truncated the partial to the 19-bit srcA
// first). Only a srcA format reconfig (W -> arrival and back; srcB too when A is bfloat8_b) brackets it; a 2-row-tile
// subblock re-programs the MOP for one row around it. Measured (harness, fastest chip, base -> this): deepseek_v3_q_a
// 37.88 -> 37.29 us, glm53_q_a_proj_rows 36.76 -> 36.22, kimi_k31_q_a_proj_rows 33.80 -> 33.58, kimi_k31_qkv_a_rows
// 46.96 -> 45.48; per-entry FPU period on kimi_k31_qkv_a_rows 9.0 -> 8.5 us (CMP-FINISH 0.60 -> 0.24 us on TRISC1).
ALWI void dest_entry(uint32_t role, uint32_t arr_mask, bool& ident_ready) {
    const bool has_arr = role != ROLE_START && arr_mask != 0;
    {
        MaybeDeviceZoneScope("CMP-MATMUL");
        tile_regs_acquire();
        for (uint32_t k = 0; k < nkb; ++k) {
            cb_wait_front(cb_act_window, act_win);
            cb_wait_front(cb_weight_window, wgt_win);
            uint32_t i0 = 0, i1 = 0;
            for (uint32_t inner = 0; inner < kb; ++inner) {
                ckernel::matmul_block(cb_act_window, cb_weight_window, i0, i1, 0, false, sb_w, sb_h, kb);
                ++i0;
                i1 += bn;
            }
            cb_pop_front(cb_act_window, act_win);
            cb_pop_front(cb_weight_window, wgt_win);
        }
    }
    if (has_arr) {
        MaybeDeviceZoneScope("CMP-ARR-WAIT");
        if (!ident_ready) {
            cb_wait_front(cb_ident, 1);
            ident_ready = true;
        }
        if (arr_mask & 1) {
            cb_wait_front(cb_arrival_e, P);
        }
        if (arr_mask & 2) {
            cb_wait_front(cb_arrival_w, P);
        }
    }
    {
        MaybeDeviceZoneScope("CMP-FINISH");
        if (has_arr) {
            const uint32_t a0 = (arr_mask & 1) ? cb_arrival_e : cb_arrival_w;
            const uint32_t a1 = (arr_mask & 2) ? cb_arrival_w : cb_arrival_e;
            reconfig_data_format_srca(cb_weight_window, a0);
            reconfig_data_format_srcb(cb_act_window, cb_ident);
            if constexpr (sb_h > 1) {
                ckernel::matmul_block_init(cb_ident, a0, false, sb_w, 1, kb);
            }
            for (uint32_t d = 0; d < 2; ++d) {
                if (arr_mask & (1u << d)) {
                    const uint32_t cb_arr = d == 0 ? cb_arrival_e : cb_arrival_w;
                    for (uint32_t r = 0; r < sb_h; ++r) {  // DEST[r * bn + c] += I x arrival[r * bn + c]
                        ckernel::matmul_block(cb_ident, cb_arr, 0, r * bn, r * bn, false, sb_w, 1, kb);
                    }
                    cb_pop_front(cb_arr, P);
                }
            }
            reconfig_data_format_srca(a1, cb_weight_window);
            reconfig_data_format_srcb(cb_ident, cb_act_window);
            if constexpr (sb_h > 1) {
                ckernel::matmul_block_init(cb_act_window, cb_weight_window, false, sb_w, sb_h, kb);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_finished, P);
        for (uint32_t t = 0; t < P; ++t) {
            pack_tile(t, cb_finished);
        }
        tile_regs_release();
        cb_push_back(cb_finished, P);
    }
}

void kernel_main() {
    using namespace ckl;
    const uint32_t half = get_arg_val<uint32_t>(0);

    if constexpr (fin_mode == 1) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_window, cb_weight_window, cb_finished);
        ckernel::matmul_block_init(cb_act_window, cb_weight_window, false, sb_w, sb_h, kb);
        bool ident_ready = false;
        for (uint32_t e = 0; e < num_entries; ++e) {
            const uint32_t word = get_common_arg_val<uint32_t>(half * num_entries + e);
            dest_entry(word & 0x3, (word >> 4) & 0x3, ident_ready);
        }
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_window, cb_weight_window, cb_partial);

    DataflowBuffer act_buf(cb_act_window), weight_buf(cb_weight_window), partial_buf(cb_partial);
    DataflowBuffer finished_buf(cb_finished), arr_e_buf(cb_arrival_e), arr_w_buf(cb_arrival_w);
    constexpr auto slot = IterationShape::tiles(P);
    const auto shape = MatmulBlockShape::of(bm / sb_h, bn / sb_w, sb_h, sb_w, kb, nkb);

    for (uint32_t e = 0; e < num_entries; ++e) {
        const uint32_t word = get_common_arg_val<uint32_t>(half * num_entries + e);
        const uint32_t role = word & 0x3;
        const uint32_t arr_mask = (word >> 4) & 0x3;

        {
            MaybeDeviceZoneScope("CMP-MATMUL");
            partial_buf.reserve_back(P);
            matmul_block<
                false,                         // transpose
                true,                          // packer_l1_acc: K accumulates in the fp32 slot
                LastBlockTarget::Interm,       // the slot is the result
                OutputCBLayout::TileRowMajor,  // row-major tiles in the slot
                matmul_config::InitMode::Short,
                InputPolicy::WaitAndPopPerKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                NoPostCompute,
                NoPreKBlock,
                NoPostKBlock,
                0,
                NoKBlockInnerDimFn,
                NoIn0Source,
                NoIn1BaseOffset,
                true>(  // caller_owns_pack_target: one reserve before, one push after
                act_buf,
                weight_buf,
                finished_buf,
                partial_buf,
                shape,
                {},
                {},
                bn,
                bn);
            partial_buf.push_back(P);
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

        if (role != ROLE_START && arr_mask != 0) {
            MaybeDeviceZoneScope("CMP-ARR-WAIT");
            if (arr_mask & 1) {
                arr_e_buf.wait_front(P);
            }
            if (arr_mask & 2) {
                arr_w_buf.wait_front(P);
            }
        }
        {
            MaybeDeviceZoneScope("CMP-FINISH");
            if (role == ROLE_START || arr_mask == 0) {
                copy<input(cb_partial), output(cb_finished)>(slot, partial_buf, finished_buf);
            } else if (arr_mask == 1) {
                add<input(cb_partial), input(cb_arrival_e), output(cb_finished)>(
                    slot, partial_buf, arr_e_buf, finished_buf);
            } else if (arr_mask == 2) {
                add<input(cb_partial), input(cb_arrival_w), output(cb_finished)>(
                    slot, partial_buf, arr_w_buf, finished_buf);
            } else {
                eltwise_chain(
                    slot,
                    BinaryFpu<BinaryFpuOp::Add, input(cb_partial), input(cb_arrival_e)>{partial_buf, arr_e_buf},
                    DestReuseBinary<BinaryFpuOp::Add, input(cb_arrival_w), DestReuseType::DEST_TO_SRCA>{arr_w_buf},
                    PackTile<output(cb_finished)>{finished_buf});
            }
        }
    }
}
