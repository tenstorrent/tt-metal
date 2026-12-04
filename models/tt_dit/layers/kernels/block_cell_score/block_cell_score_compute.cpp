// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_cell_score compute. Per pass the core holds NQ <= 4 reduced-Q tile rows of one head (32 cells each) and sees
// the head's reduced K once, group by group, a group in steps of up to KS column tiles (block_cell_score_units.hpp).
// All math in fp32 DST (full-sync, 8 tiles).
//
// Per step and resident row r:
//   scores : S[i] = q[r] @ k[i]^T for the step's column tiles, plus the pad bias on a ragged tile. One matmul per
//            inner tile at the score fidelity, or with exact matmuls LANE of them at HiFi4, one per plane of the Q
//            tile: each lane of the matrix engine then holds one product, so no product is rounded and S is the
//            fp32 sum of the exact products.
//   growth : d = max over rows of (row max of S - ref[r]), read back from cb_flag by the three threads; ref[r] is the
//            row's reference (column 0 of its tile in cb_ref, SENTINEL until the row's first step).
//   exp    : p[i] = exp(scale (S[i] - ref[r])), kept in cb_p unless d passed the threshold. Then (rare) the
//            reference becomes max(ref, row max), every sum of the row so far (its finished tiles in cb_e, its open
//            tile in cb_part, its row sums in cb_z) is multiplied by alpha = exp(scale (old ref - new ref)), and the
//            scores and p are computed again.
// Then for all rows: e += sum_i p[i] @ ksel[i], the G key cells of a block summed into its column; the open tile of
// the group waits in cb_part between steps and goes to cb_e (rows in turn) after the last one. A group with no real
// key cell stores zero tiles. SOFTMAX also keeps z += p @ ones per row (cb_z): the row sums of p in every column.
//
// After the K pass, f per cell. SOFTMAX: f = 1 / z, 0 for a pad query cell. Otherwise the references go to the writer,
// which returns each cell's block-common reference (PAD_REF for a pad cell), and f = exp(scale (ref - common)). Per
// group: w = ((e * f)^T @ ksel[0])^T, the G cells of a query block summed into rows [0, 32 / G), to the writer. Both
// transposes are in DST (exact), so e * f is the left matmul operand like p: the right one keeps fewer bits.
//
// Every fp32 buffer that is copied to DST (cb_bias, cb_e, cb_part, cb_z, cb_ref, cb_ref_new, cb_alpha, cb_fac, cb_f)
// is unpacked straight to it (UnpackToDestFp32, set by the host), so biases, references, factors and rescaled sums
// pass unrounded; the selector matmuls (at the kernel's fidelity) read p and e * f as tf32. With exact matmuls a
// selector matmul is one matmul per part of the selector (SP parts, OP for the all-ones tile), so the terms of a sum
// are not aligned to the largest of them before they are added.
//
// Named compile-time args: q_tile_rows (QT), dim_tiles (CT), block_cells (G), block_tiles (NBPT), cores_per_head,
// grid_x, num_shards, step_tiles (KS), softmax, score_fidelity, exact_matmuls, pass_rows (RP), scale_bits (fp32),
// grow_bits (fp32 bits of the growth threshold in raw score units).

#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"
#include "block_cell_score_units.hpp"
#include "internal/tt-1xx/cache.h"

namespace {
using namespace block_cell_score;

ALWI void mm_begin(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, transpose);
}

// in0 @ in1^T at a fidelity of its own: matmul_init and matmul_tiles with the fidelity as a template argument.
template <ckernel::MathFidelity FIDELITY>
ALWI void mm_transposed_begin(uint32_t in0, uint32_t in1) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<FIDELITY, MM_THROTTLE>(in0, in1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 1)));
}

template <ckernel::MathFidelity FIDELITY>
ALWI void mm_tiles(uint32_t in0, uint32_t in1, uint32_t in0_tile, uint32_t in1_tile, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, in0_tile, in1_tile)));
    MATH((llk_math_matmul<FIDELITY, MM_THROTTLE>(dst)));
}

ALWI void copy_begin(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

ALWI void pack_one(uint32_t dst, uint32_t cb) {
    CircularBuffer out(cb);
    out.reserve_back(1);
    pack_tile(dst, cb);
    out.push_back(1);
}

// Tiles first..first+count-1 of DST to the next count pages of cb.
ALWI void pack_rows(uint32_t count, uint32_t cb, uint32_t first = 0) {
    CircularBuffer out(cb);
    out.reserve_back(count);
    for (uint32_t r = 0; r < count; ++r) {
        pack_tile<true>(first + r, cb, r);
    }
    out.push_back(count);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t QT = get_named_compile_time_arg_val("q_tile_rows");
    constexpr uint32_t CT = get_named_compile_time_arg_val("dim_tiles");
    constexpr uint32_t G = get_named_compile_time_arg_val("block_cells");
    constexpr uint32_t NBPT = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t CPH = get_named_compile_time_arg_val("cores_per_head");
    constexpr uint32_t NX = get_named_compile_time_arg_val("grid_x");
    constexpr uint32_t S = get_named_compile_time_arg_val("num_shards");
    constexpr uint32_t KS = get_named_compile_time_arg_val("step_tiles");
    constexpr bool SOFTMAX = get_named_compile_time_arg_val("softmax") == 1;
    constexpr auto SCORE_FIDELITY =
        static_cast<ckernel::MathFidelity>(get_named_compile_time_arg_val("score_fidelity"));
    constexpr bool EXACT = get_named_compile_time_arg_val("exact_matmuls") == 1;
    constexpr uint32_t RP = get_named_compile_time_arg_val("pass_rows");
    constexpr uint32_t QP = EXACT ? LANE : 1;
    constexpr uint32_t SP = EXACT ? G : 1;
    constexpr uint32_t OP = EXACT ? LANE : 1;
    constexpr uint32_t SCALE = get_named_compile_time_arg_val("scale_bits");
    constexpr uint32_t GROW = get_named_compile_time_arg_val("grow_bits");
    constexpr uint32_t ONES = KSEL + G * SP;
    constexpr uint32_t N_CONST = ONES + (SOFTMAX ? OP : 0);
    static_assert(KS <= 4 && G % KS == 0, "the score tiles of one step share a DST batch");
    static_assert((QT + CPH - 1) / CPH <= MAX_ROWS, "a row's tile and its factor share a DST batch");
    static_assert(RP >= 1 && RP <= MAX_ROWS, "rows per pass");
    static_assert(!EXACT || SCORE_FIDELITY == ckernel::MathFidelity::HiFi4, "an exact product needs all four phases");

    compute_kernel_hw_startup(cb_q, cb_k, cb_p);
    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    const Rows rows = rows_of_core<QT, CPH>(ci);
    const uint32_t passes = pass_count<RP>(rows.count);
    const uint32_t nq = rows.count / passes;

    CircularBuffer cq(cb_q), ck(cb_k), cconst(cb_const), cbias(cb_bias), cmeta(cb_meta), cp(cb_p), ce(cb_e),
        cref(cb_ref), cflag(cb_flag), cnew(cb_ref_new), calpha(cb_alpha), cf(cb_f), cef(cb_ef), cpart(cb_part),
        cz(cb_z);

    cmeta.wait_front(1);
    UNPACK(invalidate_l1_cache());
    uint32_t real[S];
    for (uint32_t s = 0; s < S; ++s) {
        real[s] = read_tile_value(cb_meta, 0, META_SHARDS + s);
    }
    [[maybe_unused]] const uint32_t local_real = read_tile_value(cb_meta, 0, META_LOCAL);
    cmeta.pop_front(1);
    cconst.wait_front(N_CONST);

    for (uint32_t pass = 0; pass < passes; ++pass) {
        [[maybe_unused]] const uint32_t first_row = rows.first + pass * nq;
        cq.wait_front(nq * QP * CT);

        for (uint32_t r = 0; r < nq; ++r) {
            tile_regs_acquire();
            copy_begin(cb_const);
            copy_tile(cb_const, SENT, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, cb_ref);
            tile_regs_release();
        }
        cref.wait_front(nq);
        if constexpr (SOFTMAX) {
            tile_regs_acquire();
            copy_begin(cb_const);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_const, ZERO, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rows(nq, cb_z);
            tile_regs_release();
        }

        bool started[MAX_ROWS] = {false, false, false, false};
        uint32_t done = 0;

        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t tiles = real_tiles<QT>(real[s]);
            for (uint32_t c = 0; c < NBPT; ++c, ++done) {
                const uint32_t group = group_tiles<G>(tiles, c);
                if (group == 0) {
                    tile_regs_acquire();
                    copy_begin(cb_const);
                    for (uint32_t r = 0; r < nq; ++r) {
                        copy_tile(cb_const, ZERO, r);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_rows(nq, cb_e);
                    tile_regs_release();
                    continue;
                }
                for (uint32_t t0 = 0; t0 < group; t0 += KS) {
                    const uint32_t n = group - t0 < KS ? group - t0 : KS;
                    const bool last = t0 + KS >= group;
                    const bool ragged = last && group_ragged<G>(real[s], tiles, c);
                    ck.wait_front(KS * CT);
                    if (ragged) {
                        cbias.wait_front(1);
                    }

                    // S[i] of row r into DST i, the pad bias added to a ragged last tile. The QP planes of a Q tile
                    // accumulate in the same DST tile.
                    auto scores = [&](uint32_t r) {
                        mm_transposed_begin<SCORE_FIDELITY>(cb_q, cb_k);
                        for (uint32_t i = 0; i < n; ++i) {
                            for (uint32_t t = 0; t < CT; ++t) {
                                for (uint32_t j = 0; j < QP; ++j) {
                                    mm_tiles<SCORE_FIDELITY>(cb_q, cb_k, (r * QP + j) * CT + t, i * CT + t, i);
                                }
                            }
                        }
                        if (ragged) {
                            copy_begin(cb_bias);
                            copy_tile(cb_bias, 0, 4);
                            add_binary_tile_init();
                            add_binary_tile(n - 1, 4, n - 1);
                        }
                    };

                    // p of row r into its slots of cb_p; returns whether a score passed the row's reference by the
                    // threshold.
                    auto exponentials = [&](uint32_t r) {
                        tile_regs_acquire();
                        scores(r);
                        copy_begin(cb_ref);
                        copy_tile(cb_ref, r, 6);
                        copy_dest_values_init();
                        copy_dest_values<DataFormat::Float32>(0, 5);
                        binary_max_tile_init();
                        for (uint32_t i = 1; i < n; ++i) {
                            binary_max_tile(5, i, 5);
                        }
                        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
                        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(5);
                        sub_binary_tile_init();
                        sub_binary_tile(5, 6, 7);
                        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
                        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_COL>(7);
                        sfpu_bcast_col_init();
                        for (uint32_t i = 0; i < n; ++i) {
                            sfpu_sub_bcast_col(i, 6);
                        }
                        binop_with_scalar_tile_init();
                        for (uint32_t i = 0; i < n; ++i) {
                            mul_unary_tile(i, SCALE);
                        }
                        exp_tile_init();
                        for (uint32_t i = 0; i < n; ++i) {
                            exp_tile(i);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < n; ++i) {
                            pack_tile<true>(i, cb_p, r * KS + i);
                        }
                        pack_one(7, cb_flag);
                        tile_regs_release();

                        cflag.wait_front(1);
                        UNPACK(invalidate_l1_cache());
                        const uint32_t growth = read_tile_value(cb_flag, 0, 0);
                        cflag.pop_front(1);
                        // fp32 bits compared as signed integers: positive values keep their order, negative ones are
                        // below.
                        return static_cast<int32_t>(growth) > static_cast<int32_t>(GROW);
                    };

                    // New reference of row r from this step's scores; the row's sums so far follow it.
                    auto raise_reference = [&](uint32_t r) {
                        tile_regs_acquire();
                        scores(r);
                        binary_max_tile_init();
                        for (uint32_t i = 1; i < n; ++i) {
                            binary_max_tile(0, i, 0);
                        }
                        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
                        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
                        copy_begin(cb_ref);
                        copy_tile(cb_ref, r, 1);
                        binary_max_tile_init();
                        binary_max_tile(0, 1, 0);
                        sub_binary_tile_init();
                        sub_binary_tile(1, 0, 1);
                        binop_with_scalar_tile_init();
                        mul_unary_tile(1, SCALE);
                        exp_tile_init();
                        exp_tile(1);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_one(0, cb_ref_new);
                        pack_one(1, cb_alpha);
                        tile_regs_release();

                        cnew.wait_front(1);
                        for (uint32_t rr = 0; rr < nq; ++rr) {
                            tile_regs_acquire();
                            cref.wait_front(1);
                            const uint32_t from = rr == r ? cb_ref_new : cb_ref;
                            copy_begin(from);
                            copy_tile(from, 0, 0);
                            cref.pop_front(1);
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_one(0, cb_ref);
                            tile_regs_release();
                        }
                        cnew.pop_front(1);
                        cref.wait_front(nq);

                        // The first count tiles of cb pass through DST in order; row r's (every nq-th) times alpha.
                        auto rescale = [&](uint32_t cb, uint32_t count) {
                            CircularBuffer sums(cb);
                            for (uint32_t t = 0; t < count; ++t) {
                                tile_regs_acquire();
                                sums.wait_front(1);
                                copy_begin(cb);
                                copy_tile(cb, 0, 0);
                                sums.pop_front(1);
                                if (t % nq == r) {
                                    copy_begin(cb_alpha);
                                    copy_tile(cb_alpha, 0, 4);
                                    sfpu_bcast_col_init();
                                    sfpu_mul_bcast_col(0, 4);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                pack_one(0, cb);
                                tile_regs_release();
                            }
                        };
                        calpha.wait_front(1);
                        if (started[r]) {
                            rescale(cb_e, done * nq);
                            if constexpr (SOFTMAX) {
                                if (t0 > 0) {
                                    rescale(cb_part, nq);
                                }
                                rescale(cb_z, nq);
                            }
                        }
                        calpha.pop_front(1);
                        started[r] = true;
                    };

                    cp.reserve_back(nq * KS);
                    for (uint32_t r = 0; r < nq; ++r) {
                        // At most two rounds: after a raise no score is above the reference.
                        for (bool raise = !started[r];; raise = true) {
                            if (raise) {
                                raise_reference(r);
                            }
                            if (!exponentials(r) || raise) {
                                break;
                            }
                        }
                    }
                    cp.push_back(nq * KS);
                    ck.pop_front(KS * CT);
                    if (ragged) {
                        cbias.pop_front(1);
                    }

                    cp.wait_front(nq * KS);
                    tile_regs_acquire();
                    if (t0 > 0) {
                        cpart.wait_front(nq);
                        copy_begin(cb_part);
                        for (uint32_t r = 0; r < nq; ++r) {
                            copy_tile(cb_part, r, r);
                        }
                        cpart.pop_front(nq);
                    }
                    mm_begin(cb_p, cb_const, 0);
                    for (uint32_t r = 0; r < nq; ++r) {
                        for (uint32_t i = 0; i < n; ++i) {
                            for (uint32_t a = 0; a < SP; ++a) {
                                matmul_tiles(cb_p, cb_const, r * KS + i, KSEL + (t0 + i) * SP + a, r);
                            }
                        }
                    }
                    if constexpr (SOFTMAX) {
                        // After the e tiles: a copy to DST tile 4 + r clears the zero flags of tile r, which the first
                        // matmul into an empty tile relies on.
                        cz.wait_front(nq);
                        copy_begin(cb_z);
                        for (uint32_t r = 0; r < nq; ++r) {
                            copy_tile(cb_z, r, 4 + r);
                        }
                        cz.pop_front(nq);
                        mm_begin(cb_p, cb_const, 0);
                        for (uint32_t r = 0; r < nq; ++r) {
                            for (uint32_t i = 0; i < n; ++i) {
                                for (uint32_t j = 0; j < OP; ++j) {
                                    matmul_tiles(cb_p, cb_const, r * KS + i, ONES + j, 4 + r);
                                }
                            }
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_rows(nq, last ? cb_e : cb_part);
                    if constexpr (SOFTMAX) {
                        pack_rows(nq, cb_z, 4);
                    }
                    tile_regs_release();
                    cp.pop_front(nq * KS);
                }
            }
        }

        if constexpr (SOFTMAX) {
            // f = 1 / z per cell, 0 for a pad query cell.
            cz.wait_front(nq);
            tile_regs_acquire();
            copy_begin(cb_z);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_z, r, r);
            }
            recip_tile_init();
            for (uint32_t r = 0; r < nq; ++r) {
                recip_tile(r);
            }
            fill_tile_init();
            for (uint32_t r = 0; r < nq; ++r) {
                const uint32_t cell0 = (first_row + r) * 32;
                const uint32_t real_rows = local_real > cell0 ? local_real - cell0 : 0;
                if (real_rows < 32) {
                    fill_rows_tile(r, real_rows, 32, 0.0f);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rows(nq, cb_f);
            tile_regs_release();
            cz.pop_front(nq);
        } else {
            // The references to the writer, the block-common ones back, f per cell.
            CircularBuffer cfac(cb_fac);
            tile_regs_acquire();
            copy_begin(cb_ref);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_ref, r, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rows(nq, cb_stat);
            tile_regs_release();

            cfac.wait_front(nq);
            tile_regs_acquire();
            copy_begin(cb_ref);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_ref, r, r);
            }
            copy_begin(cb_fac);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_fac, r, 4 + r);
            }
            sub_binary_tile_init();
            for (uint32_t r = 0; r < nq; ++r) {
                sub_binary_tile(r, 4 + r, r);
            }
            binop_with_scalar_tile_init();
            for (uint32_t r = 0; r < nq; ++r) {
                mul_unary_tile(r, SCALE);
            }
            exp_tile_init();
            for (uint32_t r = 0; r < nq; ++r) {
                exp_tile(r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rows(nq, cb_f);
            tile_regs_release();
            cfac.pop_front(nq);
        }
        cref.pop_front(nq);

        cf.wait_front(nq);
        for (uint32_t j = 0; j < S * NBPT; ++j) {
            tile_regs_acquire();
            ce.wait_front(nq);
            copy_begin(cb_e);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_e, r, r);
            }
            ce.pop_front(nq);
            copy_begin(cb_f);
            for (uint32_t r = 0; r < nq; ++r) {
                copy_tile(cb_f, r, 4 + r);
            }
            sfpu_bcast_col_init();
            for (uint32_t r = 0; r < nq; ++r) {
                sfpu_mul_bcast_col(r, 4 + r);
            }
            transpose_dest_init<true>();
            for (uint32_t r = 0; r < nq; ++r) {
                transpose_dest<true>(r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rows(nq, cb_ef);
            tile_regs_release();

            cef.wait_front(nq);
            tile_regs_acquire();
            mm_begin(cb_ef, cb_const, 0);
            for (uint32_t r = 0; r < nq; ++r) {
                for (uint32_t a = 0; a < SP; ++a) {
                    matmul_tiles(cb_ef, cb_const, r, KSEL + a, r);
                }
            }
            transpose_dest_init<true>();
            for (uint32_t r = 0; r < nq; ++r) {
                transpose_dest<true>(r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rows(nq, cb_w);
            tile_regs_release();
            cef.pop_front(nq);
        }
        cf.pop_front(nq);
        cq.pop_front(nq * QP * CT);
    }
}
