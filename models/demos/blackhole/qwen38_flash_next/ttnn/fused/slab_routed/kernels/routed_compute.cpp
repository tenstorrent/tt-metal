// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routed experts, compute.  Phase 1 runs the jobs in order.  In phase 2 the weights kernel says what to do next
// and names only work whose inputs and room are there: this kernel never waits for another core, so the cores' exchange
// cannot lock up.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "routed_common.h"
#ifdef TRISC_PACK
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_silu.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace {
// silu(DEST a) * DEST b on the packer's SFPU, rounded to bf16
FORCE_INLINE void activate(uint32_t a, uint32_t b) {
    PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (false, 8), a, ::ckernel::VectorMode::RC));
    PACK((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (true, ckernel::BinaryOp::MUL, 8, false),
        a,
        b,
        a,
        ::ckernel::VectorMode::RC)));
}

// The next matmuls' in1 columns lie `tiles` apart.  A reconfiguration of SrcA undoes it.
FORCE_INLINE void column_stride(uint32_t tiles) {
    UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(get_local_cb_interface(cb_w).fifo_page_size, tiles)));
}

// What the packer has written so far is there for the unpacker
FORCE_INLINE void packed() {
    CircularBuffer flag(cb_packed);
    flag.reserve_back(1);
    flag.push_back(1);
    flag.wait_front(1);
    flag.pop_front(1);
}

// Phase 0: the halves of tile rows that the rows kernel reads, 16 rows of 80 tiles each, to ROW_MAJOR
void untilize_halves(uint32_t halves) {
    constexpr uint32_t W = 4;  // DEST window
    CircularBuffer read(cb_read), untilized(cb_untilized);
    reconfig_full_operand_srca(cb_faces);
    copy_init(cb_faces);
    pack_untilize_dest_init<W, HIDDEN>(cb_faces_rm);
    for (uint32_t i = 0; i < halves; ++i) {
        read.wait_front(1);
        untilized.reserve_back(1);
        for (uint32_t g = 0; g < HIDDEN / W; ++g) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < W; ++c) {
                copy_tile(cb_faces, (i & 1) * HIDDEN + g * W + c, c);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<W, HIDDEN>(cb_faces_rm, 1, g);
            tile_regs_release();
        }
        untilized.push_back(1);
        read.pop_front(1);
    }
    pack_untilize_uninit(cb_faces_rm);
    reconfig_full_operand_srca(cb_rm);
    pack_reconfig_data_format(cb_x);
    PACK((llk_pack_init(cb_x)));
}

// Part `part` of a job's input rows, tilized to its place in slot `slot` of cb_x (bfp8, two jobs: a compute kernel's
// own buffer, used by index)
void tilize_part(uint32_t slot, uint32_t part) {
    CircularBuffer rm(cb_rm);
    rm.wait_front(PART);
    reconfig_data_format_srca(cb_rm);
    pack_reconfig_data_format(cb_x);
    tilize_init(cb_rm, PART, cb_x);
    tilize_block(cb_rm, PART, cb_x, 0, slot * HIDDEN + part * PART);
    tilize_uninit(cb_rm, cb_x);
    rm.pop_front(PART);
}

// Whether a part lies in cb_rm: the unpacker looks and tells the others
FORCE_INLINE bool part_there() {
    uint32_t there = 0;
    UNPACK(({
        const uint16_t received = static_cast<uint16_t>(*get_cb_tiles_received_ptr(cb_rm));
        there =
            static_cast<uint16_t>(received - static_cast<uint16_t>(get_local_cb_interface(cb_rm).tiles_acked)) >= PART;
        mailbox_write(ckernel::ThreadId::MathThreadId, there);
        mailbox_write(ckernel::ThreadId::PackThreadId, there);
    }));
    MATH((there = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((there = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    return there != 0;
}

// A job's intermediate silu(gate) * up, then in its place times the rows' scores -> cb_act
// Between two columns it tilizes the next job's rows as they come: returns the parts done.
uint32_t intermediate(uint32_t slot, bool next) {
    CircularBuffer w(cb_w), act(cb_act), score(cb_score);
    act.reserve_back(INTERMEDIATE);
    uint32_t ahead = 0;
    for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
        const bool more = next && ahead < PARTS && part_there();
        if (more) {
            tilize_part(slot ^ 1, ahead++);
        }
        if (more || c == 0) {
            reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
            pack_reconfig_data_format(cb_act);
            matmul_block_init<true>(cb_x, cb_w, 0, 2, 1, HIDDEN);
            column_stride(K_PART);
        }
        tile_regs_acquire();
        for (uint32_t part = 0; part < K_PARTS; ++part) {
            w.wait_front(STREAM);
            matmul_block_k<true>(cb_x, cb_w, slot * HIDDEN + part * K_PART, 0, 0, 0, 2, 1, HIDDEN, K_PART, 1);
            w.pop_front(STREAM);
        }
        tile_regs_commit();
        // the packer thread takes DEST for its SFPU once math has committed it
        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        activate(0, 1);
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile<true>(0, cb_act, c);
        tile_regs_release();
    }
    packed();
    score.wait_front(1);
    reconfig_data_format(cb_act, cb_score);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi4>(
        cb_act, cb_score, false)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_act, cb_score)));
    // cb_act holds two jobs' tiles; its reader is the rows kernel, so this kernel's own read pointer stays at its base
    for (uint32_t t = 0; t < INTERMEDIATE; t += 4) {
        const uint32_t n = INTERMEDIATE - t < 4 ? INTERMEDIATE - t : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_act, cb_score, slot * INTERMEDIATE + t + i, 0)));
            MATH((llk_math_eltwise_binary<
                  EltwiseBinaryType::ELWMUL,
                  BroadcastType::COL,
                  DST_ACCUM_MODE,
                  MathFidelity::HiFi4,
                  EltwiseBinaryReuseDestType::NONE>(cb_act, cb_score, i, true)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, cb_act, t + i);
        }
        tile_regs_release();
    }
    score.pop_front(1);
    act.push_back(INTERMEDIATE);
    return ahead;
}

enum class Mode { NONE, DOWN, ADD };

// h W2 for the pass's 16 columns of row tile q of h, untilized from DEST
FORCE_INLINE void down(uint32_t q, bool last) {
    CircularBuffer w(cb_w), rows(cb_rows);
    w.wait_front(BATCH);
    rows.reserve_back(ROWS_PAGES);
    for (uint32_t g = 0; g < PASS_COLUMNS / 4; ++g) {
        tile_regs_acquire();
        const uint32_t m = 4 * g;
        matmul_block_k<true>(
            cb_h,
            cb_w,
            q * INTERMEDIATE,
            m % BANKS * 2 * INTERMEDIATE + m / BANKS * INTERMEDIATE,
            0,
            0,
            4,
            1,
            INTERMEDIATE,
            INTERMEDIATE,
            1);
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<4, ROWS_PAGES>(cb_rows, 1, g);
        tile_regs_release();
    }
    rows.push_back(ROWS_PAGES);
    if (last) {
        w.pop_front(BATCH);
    }
}

// zeros the sums: an empty DEST packed over them
void clear(uint32_t blocks) {
    pack_reconfig_data_format(cb_acc);
    pack_reconfig_l1_acc(0);
    PACK((llk_pack_init(cb_acc)));
    for (uint32_t t = 0; t < blocks * 32; t += 4) {
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile<true>(i, cb_acc, t + i);
        }
        tile_regs_release();
    }
}

// A block's sums, tilized, plus its gated shared partial -> cb_out
void finish(uint32_t block) {
    constexpr uint32_t HALF = PASS_COLUMNS / 2;
    CircularBuffer out(cb_out), shared(cb_shared);
    packed();
    CircularBuffer(cb_gate).wait_front(block + 1);
    for (uint32_t h = 0; h < 2; ++h) {
        reconfig_full_operand_srca(cb_acc_rm);
        pack_reconfig_data_format(cb_sum);
        tilize_init(cb_acc_rm, PASS_COLUMNS, cb_sum);
        for (uint32_t t = 0; t < HALF; ++t) {
            tile_regs_acquire();
            UNPACK((llk_unpack_tilize(cb_acc_rm, block * PASS_COLUMNS * 32 + h * HALF + t)));
            MATH((
                llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
                    0, cb_acc_rm)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_sum, SUM_FIRST + t);
            tile_regs_release();
        }
        tilize_uninit(cb_acc_rm, cb_sum);
        packed();
        shared.wait_front(HALF);
        out.reserve_back(HALF);
        pack_reconfig_data_format(cb_out);
        for (uint32_t t = 0; t < HALF; t += 4) {
            tile_regs_acquire();
            reconfig_full_operand_srca(cb_sum);
            copy_init(cb_sum);
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(cb_sum, SUM_FIRST + t + i, i);
            }
            reconfig_full_operand<SrcOrder::Reverse>(cb_gate, cb_shared);  // the gate is a diagonal
            UNPACK((llk_unpack_AB_matmul_init(cb_gate, cb_shared, 0, 4, 1, 1)));
            MATH((llk_math_matmul_init<ckernel::MathFidelity::HiFi4, MM_THROTTLE>(cb_gate, cb_shared, 0, 4, 1)));
            UNPACK((llk_unpack_AB_matmul(cb_gate, cb_shared, block, t, 4, 1, 1)));
            MATH((llk_math_matmul<ckernel::MathFidelity::HiFi4, MM_THROTTLE>(0, 4, 1)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile<true>(i, cb_out, t + i);
            }
            tile_regs_release();
        }
        out.push_back(HALF);
        shared.pop_front(HALF);
    }
    packed();  // the unpacker is done with the sums before the next half or block overwrites them
}
}  // namespace

void kernel_main() {
    const uint32_t blocks = get_arg_val<uint32_t>(0);
    CircularBuffer ctl(cb_ctl), cmd(cb_cmd);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_act);
    untilize_halves(get_arg_val<uint32_t>(1));
    ctl.wait_front(1);
    const uint32_t jobs = ctl.read_tile_value(0, 0);
    PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (true)));
    uint32_t done = 0;  // parts of the job tilized during the one before
    for (uint32_t j = 0; j < jobs; ++j) {
        for (uint32_t part = done; part < PARTS; ++part) {
            tilize_part(j & 1, part);
        }
        packed();
        done = intermediate(j & 1, j + 1 < jobs);
    }
    ctl.pop_front(1);

    Mode mode = Mode::NONE;
    const auto leave = [&]() {
        if (mode == Mode::DOWN) {
            pack_untilize_uninit(cb_rows);
        } else if (mode == Mode::ADD) {
            pack_reconfig_l1_acc(0);
        }
        mode = Mode::NONE;
    };
    while (true) {
        cmd.wait_front(1);
        const uint32_t word = cmd.read_tile_value(0, 0), op = word & 0xFF, a = (word >> 8) & 0xFF;
        if (op == OP_DOWN) {
            if (mode != Mode::DOWN) {
                leave();
                reconfig_full_operand<SrcOrder::Reverse>(cb_h, cb_w);
                matmul_block_init<true>(cb_h, cb_w, 0, 4, 1, INTERMEDIATE);
                column_stride(2 * INTERMEDIATE);
                pack_untilize_dest_init<4, ROWS_PAGES>(cb_rows);
                mode = Mode::DOWN;
            }
            down(a, (word >> 16) != 0);
        } else if (op == OP_ADD) {
            uint32_t entry[ADD_MAX / 2];
            for (uint32_t i = 0; i < (a + 1) / 2; ++i) {
                entry[i] = cmd.read_tile_value(0, 1 + i);
            }
            if (mode != Mode::ADD) {
                leave();
                reconfig_full_operand_srca(cb_land);
                copy_init(cb_land);
                pack_reconfig_data_format(cb_acc);
                PACK((llk_pack_init(cb_acc)));
                pack_reconfig_l1_acc(1);
                mode = Mode::ADD;
            }
            tile_regs_acquire();
            for (uint32_t i = 0; i < a; ++i) {
                copy_tile(cb_land, LAND_FIRST + ((entry[i / 2] >> (16 * (i & 1))) & 0xFF), i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < a; ++i) {
                pack_tile<true>(i, cb_acc, (entry[i / 2] >> (16 * (i & 1) + 8)) & 0xFF);
            }
            tile_regs_release();
        } else {
            leave();
            if (op == OP_FINAL) {
                finish(a);
            } else if (op == OP_CLEAR) {
                clear(blocks);
            }
        }
        cmd.pop_front(1);
        if (op == OP_END) {
            break;
        }
    }
}
