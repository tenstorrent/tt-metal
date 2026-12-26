// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Split MoE half, compute. Router helper (x < 8, y < 8; column c = h % 16, K quarter q = h / 16, h = 8y + x): hidden
// tiles 20q..20q+19 times its router run (BF8) at HiFi4 (the routed group compiles LoFi; the router matmul selects its
// fidelity explicitly) -> one fp32 partial tile. Scan cores (s, 9) sum their K quarters; the leader (0, 9) also takes
// the softmax over the 10 selected logits (router_compute.h; their own kernel group, HiFi4). Gate/up core: the hidden
// row tile (80 bf16 tiles, row 0) times its gate and up columns (BF4, gate tiles 0-79, up 80-159) into dest 0 / 1 with
// fp32 accumulation, packed; then h = silu(gate) * up * score (score tile row 0 = the slot's bf16 weight) -> cb_h. Down
// core (every core of the 10 x 8 rectangle): the 50 gathered h rows (slot-major, 5 K tiles per slot) times this output
// column's 50 W_down tiles -> cb_out. Shared expert cores (row 8, their own kernel group: BF8 weights): core (j, 8), j
// < 5, computes the shared h = silu(gate) * up * sigmoid(scalar) for column j (the sigmoid tile arrives from core (5,
// 8), which computes sigmoid(x . w_scalar)); the down cores add the shared rows' 5 K tiles (BF8, cb wds) to the same
// dest. Compile-time args: 0 cb x, 1 cb w, 2 cb gu, 3 cb score, 4 cb h, 5 cb hall, 6 cb wd, 7 cb out, 8 cb shared w,
//   9 cb shared wd, 10 cb rw, 11 cb rp, 12 cb part, 13 cb log, 14 cb top, 15 cb shift, 16 cb exps, 17 cb scaler,
//   18 cb recip, 19 cb wts.

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "router_compute.h"
#include "router_lists.h"
#include "roles.h"
#include "api/debug/kernel_profiler.hpp"

namespace ckernel {
// x . W_router for one helper: k_tiles at HiFi4 into dest 0 (fp32), whatever the kernel's MATH_FIDELITY
template <uint32_t c_x, uint32_t c_w, uint32_t k_tiles>
inline void router_matmul_hifi4(uint32_t x_first) {
    matmul_block_init(c_x, c_w, 0, 1, 1, 1);
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(c_x, c_w, 0, 1, 1)));
    for (uint32_t k = 0; k < k_tiles; ++k) {
        UNPACK((llk_unpack_AB_matmul(c_x, c_w, x_first + k, k, 1, 1, 1)));
        MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(0, 1, 1)));
    }
}
// silu and the product on faces 0 and 1 only, `iterations` per face (each covers 4 rows x 8 columns; 8 = tile rows
// 0-15: the h rows the down cores read)
template <int iterations>
ALWI void silu_tile_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, iterations), idst, VectorMode::R));
}
template <int iterations>
ALWI void mul_binary_tile_rows(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, iterations, DST_ACCUM_MODE),
        idst0,
        idst1,
        odst,
        VectorMode::R)));
}
}  // namespace ckernel

// Data format changes; `shape`: the tile shape may change with it (short tiles beside the 32 x 32 weights)
template <bool shape>
ALWI void srca(uint32_t cb) {
    if constexpr (shape) {
        reconfig_full_operand_srca(cb);
    } else {
        reconfig_data_format_srca(cb);
    }
}
template <bool shape>
ALWI void operands(uint32_t a, uint32_t b) {
    if constexpr (shape) {
        reconfig_full_operand(a, b);
    } else {
        reconfig_data_format(a, b);
    }
}
template <bool shape>
ALWI void pack_to(uint32_t cb) {
    pack_reconfig_data_format<shape>(cb);
}

void kernel_main() {
    constexpr uint32_t c_x = get_compile_time_arg_val(0);
    constexpr uint32_t c_w = get_compile_time_arg_val(1);
    constexpr uint32_t c_gu = get_compile_time_arg_val(2);
    constexpr uint32_t c_score = get_compile_time_arg_val(3);
    constexpr uint32_t c_h = get_compile_time_arg_val(4);
    constexpr uint32_t c_hall = get_compile_time_arg_val(5);
    constexpr uint32_t c_wd = get_compile_time_arg_val(6);
    constexpr uint32_t c_out = get_compile_time_arg_val(7);
    constexpr uint32_t c_ws = get_compile_time_arg_val(8);
    constexpr uint32_t c_wds = get_compile_time_arg_val(9);
    constexpr uint32_t c_rw = get_compile_time_arg_val(10);
    constexpr uint32_t c_rp = get_compile_time_arg_val(11);
    constexpr uint32_t c_part = get_compile_time_arg_val(12);
    constexpr uint32_t c_log = get_compile_time_arg_val(13);
    constexpr uint32_t c_top = get_compile_time_arg_val(14);
    constexpr uint32_t c_shift = get_compile_time_arg_val(15);
    constexpr uint32_t c_exps = get_compile_time_arg_val(16);
    constexpr uint32_t c_scaler = get_compile_time_arg_val(17);
    constexpr uint32_t c_recip = get_compile_time_arg_val(18);
    constexpr uint32_t c_wts = get_compile_time_arg_val(19);
    constexpr uint32_t c_acc = get_compile_time_arg_val(20);  // fp32 running down sum between rounds
    constexpr uint32_t c_ctl = get_compile_time_arg_val(21);  // the union size, from the writer
    constexpr uint32_t rows = get_compile_time_arg_val(22);
    constexpr bool gu_stream = get_compile_time_arg_val(23) == 1;        // the reader pushes cb_w one run at a time
    constexpr bool gu_run_pop = get_compile_time_arg_val(27) == 1;       // cb_w popped run by run (with gu_stream)
    constexpr bool round_pipe = get_compile_time_arg_val(28) == 1;       // round k + 1's gate/up before round k's down
    constexpr bool x_quarter_first = get_compile_time_arg_val(24) == 1;  // a helper's router quarter is pushed first
    constexpr bool gu_rows_sfpu = get_compile_time_arg_val(25) == 1;     // h = silu(gate) * up * score on faces 0-1
    // the SFPU ops cover only the decode rows: 2 iterations per 4 rows per face (rows <= 8), else tile rows 0-15
    constexpr bool row_iter = get_compile_time_arg_val(26) == 1;
    constexpr int sfpu_iter = row_iter ? 2 * ((rows + 3) / 4) : 8;
    // 1: the hidden rows and everything computed from them are 4 x 32 tiles (rows <= 4), the weights and c_acc 32 x 32
    constexpr bool short_tiles = get_compile_time_arg_val(29) == 1;
    // a scan core's unpack and pack RISCs take the top-10 of one of the four rows each (router_lists.h)
    constexpr bool risc_split = get_compile_time_arg_val(30) == 1 && rows == router_phase::SPLIT_RISCS;
    constexpr uint32_t c_cand = get_compile_time_arg_val(31), c_scan = get_compile_time_arg_val(32);
    constexpr bool lean_topk = get_compile_time_arg_val(33) == 1, kway_regs = get_compile_time_arg_val(34) == 1;
    constexpr uint32_t run_tiles = 20;
    constexpr uint32_t shared_tiles = 5;
    constexpr uint32_t k_tiles = 80;
    constexpr uint32_t slots = 10;
    const auto core = roles::here();
    const uint32_t x = core.x, y = core.y;
    const bool is_down = x < 10 && y < 8, is_gu = is_down && y * 10 + x < 50;
    if (y == 9) {
        if (x < 8) {
            router_compute::scan_sums_rows<c_part, c_log, 2>(rows);
            if constexpr (risc_split) {
                using namespace router_phase;
                // the pack RISC sees its own push once the packer is done, as a consumer does
                UNPACK(({
                    llk_wait_tiles(c_log, COLS_PER_SCAN * rows);
                    compute_scan_row<kway_regs, lean_topk>(
                        get_local_cb_interface(c_log).fifo_rd_ptr << 4,
                        get_local_cb_interface(c_scan).fifo_rd_ptr << 4,
                        get_local_cb_interface(c_cand).fifo_rd_ptr << 4,
                        x,
                        UNPACK_ROW);
                }));
                PACK(({
                    const uint16_t pushed = get_local_cb_interface(c_log).tiles_received;
                    while (static_cast<uint16_t>(
                               reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(c_log)))) != pushed);
                    compute_scan_row<kway_regs, lean_topk>(
                        get_local_cb_interface(c_log).fifo_wr_ptr << 4,
                        get_local_cb_interface(c_scan).fifo_wr_ptr << 4,
                        get_local_cb_interface(c_cand).fifo_wr_ptr << 4,
                        x,
                        PACK_ROW);
                }));
            }
            if (x == 0) {
                router_compute::softmax<c_top, c_shift, c_exps, c_scaler, c_recip, c_wts>();
            }
        }
        return;
    }
    if (y == 8 && x <= 5) {
        // shared expert: gate/up column pair (x < 5) or the scalar gate (x == 5)
        DataflowBuffer xb(c_x);
        DataflowBuffer w(c_ws);
        DataflowBuffer gu(c_gu);
        DataflowBuffer h(c_h);
        const uint32_t cols = x < 5 ? 2 : 1;
        compute_kernel_hw_startup<SrcOrder::Reverse>(c_x, c_ws, c_gu);
        matmul_block_init(c_x, c_ws, 0, 1, 1, 1);
        tile_regs_acquire();
        xb.wait_front(k_tiles);
        w.wait_front(cols * k_tiles);
        for (uint32_t k = 0; k < k_tiles; ++k) {
            for (uint32_t c = 0; c < cols; ++c) {
                matmul_block(c_x, c_ws, k, c * k_tiles + k, c, 0, 1, 1, 1);
            }
        }
        w.pop_front(cols * k_tiles);
        if (x == 5) {
            sigmoid_tile_init();
            if constexpr (row_iter) {
                sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, sfpu_iter>(0);  // the writer reads (r, 0)
            } else {
                sigmoid_tile(0);
            }
            tile_regs_commit();
            h.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, c_h);
            tile_regs_release();
            h.push_back(1);
            xb.pop_front(k_tiles);
            return;
        }
        tile_regs_commit();
        gu.reserve_back(2);
        tile_regs_wait();
        pack_tile(0, c_gu);
        pack_tile(1, c_gu);
        tile_regs_release();
        gu.push_back(2);
        xb.pop_front(k_tiles);
        DataflowBuffer sig(c_score);
        gu.wait_front(2);
        sig.wait_front(1);
        h.reserve_back(1);
        tile_regs_acquire();
        srca<short_tiles>(c_gu);
        copy_init(c_gu);
        copy_tile(c_gu, 0, 0);
        silu_tile_init();
        if constexpr (row_iter) {
            ckernel::silu_tile_rows<sfpu_iter>(0);
        } else {
            silu_tile(0);
        }
        copy_init(c_gu);
        copy_tile(c_gu, 1, 1);
        mul_binary_tile_init();
        if constexpr (row_iter) {
            ckernel::mul_binary_tile_rows<sfpu_iter>(0, 1, 0);
        } else {
            mul_binary_tile(0, 1, 0);
        }
        srca<short_tiles>(c_score);
        copy_init(c_score);
        copy_tile(c_score, 0, 1);
        mul_binary_tile_init();
        if constexpr (row_iter) {
            ckernel::mul_binary_tile_rows<sfpu_iter>(0, 1, 0);
        } else {
            mul_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_h);
        tile_regs_release();
        gu.pop_front(2);
        sig.pop_front(1);
        h.push_back(1);
        return;
    }
    if (!is_down) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_x, c_w, c_gu);
    if (x < 8) {
        // router helper: one fp32 partial of x . W_router
        DeviceZoneScopedN("moe.router.mm");
        const uint32_t h = 8 * y + x, q = h / 16;
        DataflowBuffer xb(c_x);
        DataflowBuffer rw(c_rw);
        DataflowBuffer rp(c_rp);
        constexpr uint32_t x_router_pages = x_quarter_first ? k_tiles / 4 : k_tiles;
        xb.wait_front(x_router_pages);
        rw.wait_front(20);
        operands<short_tiles>(c_rw, c_x);
        tile_regs_acquire();
        ckernel::router_matmul_hifi4<c_x, c_rw, 20>(20 * q);
        tile_regs_commit();
        rp.reserve_back(1);
        tile_regs_wait();
        pack_to<short_tiles>(c_rp);
        pack_tile(0, c_rp);
        tile_regs_release();
        rp.push_back(1);
        rw.pop_front(20);
        if (!is_gu) {
            xb.pop_front(x_router_pages);
        }
        operands<short_tiles>(c_w, c_x);
        pack_to<short_tiles>(c_gu);
    }
    // rounds of the rows' expert union: round k covers union slots 10k .. 10k + n_k - 1; gate/up core g computes
    // slot 10k + g / 5 when g < 5 n_k, then every rectangle core adds the round's down products to its running sum
    // (fp32, packed to c_acc between rounds and unpacked straight to dest: exact), the shared rows after the last round
    const uint32_t g = y * 10 + x;
    DataflowBuffer ctl(c_ctl);
    ctl.wait_front(1);
    const uint32_t union_count = read_tile_value(c_ctl, 0, 0);
    ctl.pop_front(1);
    const uint32_t rounds = (union_count + slots - 1) / slots;
    DataflowBuffer xb(c_x);
    DataflowBuffer w(c_w);
    DataflowBuffer gu(c_gu);
    DataflowBuffer score(c_score);
    DataflowBuffer h(c_h);
    DataflowBuffer hall(c_hall);
    DataflowBuffer wd(c_wd);
    DataflowBuffer wds(c_wds);
    DataflowBuffer acc(c_acc);
    DataflowBuffer out(c_out);
    // gate/up core g: slot 10k + g / 5 of union round k when g < 5 n_k -> h page k
    auto gate_up = [&](uint32_t k) {
        const uint32_t n = union_count - slots * k < slots ? union_count - slots * k : slots;
        if (is_gu && g < 5 * n) {
            DeviceZoneScopedN("moe.gu.mm");
            operands<short_tiles>(c_w, c_x);
            pack_to<short_tiles>(c_gu);
            matmul_block_init(c_x, c_w, 0, 1, 1, 1);
            tile_regs_acquire();
            xb.wait_front(k_tiles);
            if constexpr (gu_stream) {
                // runs 0-3: the gate column's K quarters (dest 0), 4-7: the up column's (dest 1); each dest still
                // accumulates its 80 K tiles in K order
                for (uint32_t r = 0; r < 8; ++r) {
                    w.wait_front(gu_run_pop ? run_tiles : (r + 1) * run_tiles);
                    const uint32_t dst = r < 4 ? 0 : 1, first = (r % 4) * run_tiles;
                    const uint32_t at = gu_run_pop ? 0 : r * run_tiles;
                    for (uint32_t t = 0; t < run_tiles; ++t) {
                        matmul_block(c_x, c_w, first + t, at + t, dst, 0, 1, 1, 1);
                    }
                    if constexpr (gu_run_pop) {
                        w.pop_front(run_tiles);
                    }
                }
            } else {
                w.wait_front(2 * k_tiles);
                for (uint32_t t = 0; t < k_tiles; ++t) {
                    matmul_block(c_x, c_w, t, t, 0, 0, 1, 1, 1);
                    matmul_block(c_x, c_w, t, k_tiles + t, 1, 0, 1, 1, 1);
                }
            }
            if constexpr (!(gu_stream && gu_run_pop)) {
                w.pop_front(2 * k_tiles);
            }
            tile_regs_commit();
            gu.reserve_back(2);
            tile_regs_wait();
            pack_tile(0, c_gu);
            pack_tile(1, c_gu);
            tile_regs_release();
            gu.push_back(2);

            gu.wait_front(2);
            score.wait_front(1);
            h.reserve_back(1);
            tile_regs_acquire();
            srca<short_tiles>(c_gu);
            copy_init(c_gu);
            copy_tile(c_gu, 0, 0);
            silu_tile_init();
            if constexpr (gu_rows_sfpu) {
                ckernel::silu_tile_rows<sfpu_iter>(0);
            } else {
                silu_tile(0);
            }
            copy_init(c_gu);
            copy_tile(c_gu, 1, 1);
            mul_binary_tile_init();
            if constexpr (gu_rows_sfpu) {
                ckernel::mul_binary_tile_rows<sfpu_iter>(0, 1, 0);
            } else {
                mul_binary_tile(0, 1, 0);
            }
            srca<short_tiles>(c_score);
            copy_init(c_score);
            copy_tile(c_score, 0, 1);
            mul_binary_tile_init();
            if constexpr (gu_rows_sfpu) {
                ckernel::mul_binary_tile_rows<sfpu_iter>(0, 1, 0);
            } else {
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to<short_tiles>(c_h);
            pack_tile(0, c_h);
            tile_regs_release();
            gu.pop_front(2);
            score.pop_front(1);
            h.push_back(1);
        }
    };
    // every rectangle core: round k's down products into the running sum
    auto down = [&](uint32_t k) {
        const uint32_t n = union_count - slots * k < slots ? union_count - slots * k : slots;
        const bool last = k + 1 == rounds;
        DeviceZoneScopedN("moe.down.mm");
        // whole-CB rounds (the writer pushes all 55 hall and 50 wd pages; the first `tiles` / 5 n are this round's)
        hall.wait_front(50 + shared_tiles);
        wd.wait_front(5 * slots);
        tile_regs_acquire();
        if (k > 0) {
            acc.wait_front(1);
            srca<short_tiles>(c_acc);
            copy_init(c_acc);
            copy_tile(c_acc, 0, 0);
            acc.pop_front(1);
        }
        operands<short_tiles>(c_wd, c_hall);
        matmul_block_init(c_hall, c_wd, 0, 1, 1, 1);
        for (uint32_t t = 0; t < 5 * n; ++t) {
            matmul_block(c_hall, c_wd, t, t, 0, 0, 1, 1, 1);
        }
        wd.pop_front(5 * slots);
        if (last) {
            // the shared expert's 5 K tiles (BF8) into the same dest: routed partial + gated shared partial
            wds.wait_front(shared_tiles);
            srca<short_tiles>(c_wds);
            matmul_block_init(c_hall, c_wds, 0, 1, 1, 1);
            for (uint32_t t = 0; t < shared_tiles; ++t) {
                matmul_block(c_hall, c_wds, 5 * n + t, t, 0, 0, 1, 1, 1);
            }
            wds.pop_front(shared_tiles);
        }
        tile_regs_commit();
        const uint32_t dst_cb = last ? c_out : c_acc;
        if (last) {
            out.reserve_back(1);
        } else {
            acc.reserve_back(1);
        }
        tile_regs_wait();
        pack_to<short_tiles>(dst_cb);
        pack_tile(0, dst_cb);
        tile_regs_release();
        if (last) {
            out.push_back(1);
        } else {
            acc.push_back(1);
        }
        hall.pop_front(50 + shared_tiles);
    };
    if constexpr (round_pipe) {
        // round k + 1's h rows before round k's down products: the down cores pull them as soon as round k is summed
        gate_up(0);
        for (uint32_t k = 0; k < rounds; ++k) {
            if (k + 1 < rounds) {
                gate_up(k + 1);
            }
            down(k);
        }
    } else {
        for (uint32_t k = 0; k < rounds; ++k) {
            gate_up(k);
            down(k);
        }
    }
    if (is_gu) {
        xb.pop_front(k_tiles);
    }
}
