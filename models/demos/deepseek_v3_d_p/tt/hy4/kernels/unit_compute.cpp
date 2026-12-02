// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The sliced routed experts as a UNIT program (tt/hy4/shared_experts.py routed_unit; the trim "unit"), compute.
//
// One core, one expert-slice, all of its tile rows: gate / up, the clamped SiLU-GLU and down, with the tile calls of
// the routed-expert op's compute kernel (ttnn/.../unified_routed_expert_ffn/device/kernels/compute/fused_swiglu.cpp:
// matmul_phase_fused_gu, binary_activation_phase, matmul_phase) in that kernel's order, so that an output tile is
// the op's in every bit:
//   x      row-major bf16, tilized a K-block at a time into Bfp8_b (the op's tilize helper and modes);
//   gate, up   per K-block of BW tiles: matmul_block over the block's K tiles into DEST (LoFi, bf16 DEST), then
//          pack_tile<true> into the Float16_b partials: the packer overwrites at block 0 and accumulates in L1 from
//          block 1 on, with the packer drained between blocks;
//   activation   the two raw partials copied into DEST four output tiles at a time, clamped_silu_glu_tile, packed
//          as Bfp8_b;
//   down   K-blocks of ONE tile (the sliced shape's: in0_block_w_d = 1), the same pack-accumulate into Float16_b
//          partials, then partials -> DEST -> the output's Bfp8_b.
// What differs from the op is what does not enter a tile's arithmetic: the 8 N tiles of gate / up are ONE sub-block
// (the op: one tile a core), down's N tiles go in parts of P tiles with sub-blocks of W (the op: 18 tiles a core in
// sub-blocks of 6), and the activated tiles are read where the activation packed them (the op multicasts them).
//
// Buffers (one producer, one consumer each): cb_x_rm reader -> unpack; cb_x pack -> unpack (one K-block: M_MAX
// strips, always pushed and popped whole); cb_gate reader -> unpack; cb_up writer -> unpack; cb_pg, cb_pu (partials)
// pack -> unpack; cb_act pack -> unpack (the chunk's M_MAX x N_GU tiles, popped after the last part); cb_down
// reader -> unpack; cb_pd pack -> unpack; cb_out pack -> writer.
//
// compile-time args: [cb_x_rm, cb_x, cb_gate, cb_up, cb_pg, cb_pu, cb_act, cb_down, cb_pd, cb_out, cb_param,
//                     M_MAX, P, BW, NB, N_GU, KD, ND, W]

#include <cstdint>

#include "api/compute/clamped_silu_glu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

namespace {
// the packer drained before the next K-block accumulates on the same L1 slots (the op's
// drain_packer_before_reaccumulate)
FORCE_INLINE void drain_packer() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK)); }
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_x_rm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(2);
    constexpr uint32_t cb_up = get_compile_time_arg_val(3);
    constexpr uint32_t cb_pg = get_compile_time_arg_val(4);
    constexpr uint32_t cb_pu = get_compile_time_arg_val(5);
    constexpr uint32_t cb_act = get_compile_time_arg_val(6);
    constexpr uint32_t cb_down = get_compile_time_arg_val(7);
    constexpr uint32_t cb_pd = get_compile_time_arg_val(8);
    constexpr uint32_t cb_out = get_compile_time_arg_val(9);
    constexpr uint32_t cb_param = get_compile_time_arg_val(10);
    constexpr uint32_t M_MAX = get_compile_time_arg_val(11);
    constexpr uint32_t P = get_compile_time_arg_val(12);
    constexpr uint32_t BW = get_compile_time_arg_val(13);
    constexpr uint32_t NB = get_compile_time_arg_val(14);
    constexpr uint32_t N_GU = get_compile_time_arg_val(15);
    constexpr uint32_t KD = get_compile_time_arg_val(16);
    constexpr uint32_t ND = get_compile_time_arg_val(17);
    constexpr uint32_t W = get_compile_time_arg_val(18);
    constexpr uint32_t ACT = 4;  // output tiles an acquire in the activation (two DEST tiles each of a bf16 DEST's 8)
    static_assert(N_GU <= 8 && W <= 8 && P % W == 0 && ND % P == 0 && KD == N_GU);
    static_assert(DST_ACCUM_MODE == 0, "a bf16 DEST: the op's (fp32_dest_acc_en false)");

    // first compute call, as the op: MMIO configuration of the three units
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_gate, cb_pg);

    CircularBuffer param_cb(cb_param);
    param_cb.wait_front(1);  // pushed once by the reader, before anything else; never popped
    // the tile rows of the core's two tasks (unit_reader.cpp: a task = some rows of one slice), read on the unpack
    // thread and handed to the two others as ONE mailbox word (16 bits a task)
    constexpr uint32_t TASKS = 2;
    uint32_t packed = 0;
    UNPACK(({
        const uint32_t param_l1 = get_local_cb_interface(cb_param).fifo_rd_ptr << 4;
        const volatile tt_l1_ptr uint32_t* param = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(param_l1);
        packed = (param[0] & 0xFFFFu) | ((param[1] & 0xFFFFu) << 16);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, packed);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, packed);
    }));
    MATH(packed = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(packed = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    const uint32_t task_rows[TASKS] = {packed & 0xFFFFu, packed >> 16};
    if (task_rows[0] == 0 && task_rows[1] == 0) {
        return;
    }

    clamped_silu_glu_tile_init();  // (the op: once, before its expert loop)

    CircularBuffer x_cb(cb_x);
    CircularBuffer gate_cb(cb_gate);
    CircularBuffer up_cb(cb_up);
    CircularBuffer pg_cb(cb_pg);
    CircularBuffer pu_cb(cb_pu);
    CircularBuffer act_cb(cb_act);
    CircularBuffer down_cb(cb_down);
    CircularBuffer pd_cb(cb_pd);
    CircularBuffer out_cb(cb_out);

    for (uint32_t task = 0; task < TASKS; ++task) {
        const uint32_t T = task_rows[task];
        for (uint32_t row0 = 0; row0 < T; row0 += M_MAX) {
            const uint32_t M = (T - row0 < M_MAX) ? (T - row0) : M_MAX;  // this chunk's tile rows

            // ---------------------------------------------------------------- gate and up (matmul_phase_fused_gu)
            reconfig_data_format(cb_gate, cb_x);  // (in1 -> SrcA, in0 -> SrcB)
            matmul_block_init(cb_x, cb_gate, 0, N_GU, 1, BW);
            pack_reconfig_data_format(cb_pg);
            PACK((llk_pack_reconfig_l1_acc(0)));
            pg_cb.reserve_back(M_MAX * N_GU);
            pu_cb.reserve_back(M_MAX * N_GU);
            for (uint32_t b = 0; b < NB; ++b) {
                // the K-block's x tilized (the op's tilize_owned_block), then the state the matmul of block b needs
                PACK((llk_pack_reconfig_l1_acc(0)));
                compute_kernel_lib::tilize<
                    BW,
                    cb_x_rm,
                    cb_x,
                    compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
                    compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
                    compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure>(M);
                if (M < M_MAX) {  // (the block is always pushed whole: its tiles are read by index from its start)
                    x_cb.reserve_back((M_MAX - M) * BW);
                    x_cb.push_back((M_MAX - M) * BW);
                }
                reconfig_data_format_srca(cb_gate);
                matmul_block_init(cb_x, cb_gate, 0, N_GU, 1, BW);
                pack_reconfig_data_format(cb_x, cb_pg);
                PACK((llk_pack_reconfig_l1_acc(b == 0 ? 0 : 1)));

                x_cb.wait_front(M_MAX * BW);
                gate_cb.wait_front(BW * N_GU);
                up_cb.wait_front(BW * N_GU);
                for (uint32_t m = 0; m < M; ++m) {
                    // gate: x * gate -> its partials
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < BW; ++k) {
                        matmul_block(cb_x, cb_gate, m * BW + k, k * N_GU, 0, 0, N_GU, 1, BW);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < N_GU; ++i) {
                        pack_tile<true>(i, cb_pg, m * N_GU + i);
                    }
                    tile_regs_release();
                    // up: the same x, the up weights -> its partials
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < BW; ++k) {
                        matmul_block(cb_x, cb_up, m * BW + k, k * N_GU, 0, 0, N_GU, 1, BW);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < N_GU; ++i) {
                        pack_tile<true>(i, cb_pu, m * N_GU + i);
                    }
                    tile_regs_release();
                }
                if (b == 0) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
                drain_packer();
                x_cb.pop_front(M_MAX * BW);
                gate_cb.pop_front(BW * N_GU);
                up_cb.pop_front(BW * N_GU);
            }
            pg_cb.push_back(M_MAX * N_GU);
            pu_cb.push_back(M_MAX * N_GU);
            PACK((llk_pack_reconfig_l1_acc(0)));

            // ---------------------------------------------------------------- activation (binary_activation_phase)
            pg_cb.wait_front(M_MAX * N_GU);
            pu_cb.wait_front(M_MAX * N_GU);
            pack_reconfig_data_format(cb_act);
            reconfig_data_format_srca(cb_up, cb_pg);  // (SrcA was on the up weights)
            copy_init(cb_pg);
            const uint32_t tiles = M * N_GU;
            for (uint32_t base = 0; base < tiles; base += ACT) {
                const uint32_t c = (tiles - base < ACT) ? (tiles - base) : ACT;
                tile_regs_acquire();
                for (uint32_t j = 0; j < c; ++j) {
                    copy_tile(cb_pg, base + j, j);
                    copy_tile(cb_pu, base + j, c + j);
                }
                for (uint32_t j = 0; j < c; ++j) {
                    clamped_silu_glu_tile(j, c + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                act_cb.reserve_back(c);
                for (uint32_t j = 0; j < c; ++j) {
                    pack_tile(j, cb_act);
                }
                act_cb.push_back(c);
                tile_regs_release();
            }
            if (M < M_MAX) {
                act_cb.reserve_back((M_MAX - M) * N_GU);
                act_cb.push_back((M_MAX - M) * N_GU);
            }
            pg_cb.pop_front(M_MAX * N_GU);
            pu_cb.pop_front(M_MAX * N_GU);

            // ---------------------------------------------------------------- down, an N part at a time (matmul_phase)
            act_cb.wait_front(M_MAX * N_GU);  // tile (m, k) at m * N_GU + k, for every part
            for (uint32_t p0 = 0; p0 < ND; p0 += P) {
                reconfig_data_format(cb_down, cb_act);  // (in1 -> SrcA, in0 -> SrcB)
                matmul_block_init(cb_act, cb_down, 0, W, 1, 1);
                pack_reconfig_data_format(cb_pd);
                PACK((llk_pack_reconfig_l1_acc(0)));  // K row 0 overwrites
                pd_cb.reserve_back(M_MAX * P);
                for (uint32_t k = 0; k < KD; ++k) {
                    down_cb.wait_front(P);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t n = 0; n < P; n += W) {
                            tile_regs_acquire();
                            matmul_block(cb_act, cb_down, m * N_GU + k, n, 0, 0, W, 1, 1);
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < W; ++i) {
                                pack_tile<true>(i, cb_pd, m * P + n + i);
                            }
                            tile_regs_release();
                        }
                    }
                    if (k == 0) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                    drain_packer();
                    down_cb.pop_front(P);
                }
                pd_cb.push_back(M_MAX * P);
                PACK((llk_pack_reconfig_l1_acc(0)));
                // the part's partials through DEST into the output's format
                pack_reconfig_data_format(cb_out);
                reconfig_data_format_srca(cb_down, cb_pd);
                copy_init(cb_pd);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < P; n += W) {
                        tile_regs_acquire();
                        pd_cb.wait_front(W);
                        for (uint32_t i = 0; i < W; ++i) {
                            copy_tile(cb_pd, i, i);
                        }
                        pd_cb.pop_front(W);
                        tile_regs_commit();
                        tile_regs_wait();
                        out_cb.reserve_back(W);
                        for (uint32_t i = 0; i < W; ++i) {
                            pack_tile(i, cb_out);
                        }
                        out_cb.push_back(W);
                        tile_regs_release();
                    }
                }
                if (M < M_MAX) {
                    pd_cb.wait_front((M_MAX - M) * P);
                    pd_cb.pop_front((M_MAX - M) * P);
                }
            }
            act_cb.pop_front(M_MAX * N_GU);
        }
    }
}
