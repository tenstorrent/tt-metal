// SPDX-License-Identifier: Apache-2.0
// Sparse-prefill attention over each unit's union records, one program per chip (the chip's own keys).
//
// Unit u = query rows 16 u .. 16 u + 15 of the tile-aligned chunk; its attention rows are (query, head), 256 rows =
// 8 row tiles (row tile rt: queries 2 rt, 2 rt + 1, 16 heads each); Q is [16 T, 256] bf16, pre-scaled by 1/16.
// Records (idx_pass.cpp, PASS 5): local key index L = 32 j + col (cache row pt[j] * 32 + col) and the 16-bit mask of
// the unit's queries that selected it. 32 records form one key tile: K|V rows read by NCRISC (1 KB each), tilized
// by TRISC; the per-query mask enters the scores as + E_rt x Bm (E_rt: query of each row; Bm: 0 / -1e30 per query
// and record). Online softmax as the decode stage (S = hi + lo split, P = exp((hi - m) + lo), l = P x ONES).
// Outputs per row: O (unnormalized, fp32), m, l (fp32 tiles; m in column 0, l in every column); the caller combines
// the chips (alpha_c = exp(m_c - M), O = sum alpha_c O_c / sum alpha_c l_c). Empty unit: O = 0, m = -1e30, l = 0.
//
// common RT args: kv, pt, pt_bytes, q, rec, cnt, const, o, m, l; per-core: nu, u_0 .. u_{nu-1}
#include "../../../fused/kernels/fused_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "../../../fused/kernels/sfpu_round.h"
#endif

#define NAMED(x) get_named_compile_time_arg_val(x)
constexpr uint32_t CAP = NAMED("CAP");
constexpr uint32_t KPU = NAMED("KPU");  // key tiles per online-softmax update (1 or 2)
constexpr uint32_t cb_const = NAMED("cb_const");
constexpr uint32_t cb_q = NAMED("cb_q");
constexpr uint32_t cb_kvrm = NAMED("cb_kvrm");
constexpr uint32_t cb_kv = NAMED("cb_kv");
constexpr uint32_t cb_bm = NAMED("cb_bm");
constexpr uint32_t cb_s = NAMED("cb_s");
constexpr uint32_t cb_cm = NAMED("cb_cm");
constexpr uint32_t cb_m = NAMED("cb_m");
constexpr uint32_t cb_mn = NAMED("cb_mn");
constexpr uint32_t cb_l = NAMED("cb_l");
constexpr uint32_t cb_corr = NAMED("cb_corr");
constexpr uint32_t cb_p = NAMED("cb_p");
constexpr uint32_t cb_o = NAMED("cb_o");
constexpr uint32_t cb_out = NAMED("cb_out");
constexpr uint32_t cb_meta = NAMED("cb_meta");
constexpr uint32_t cb_pt = NAMED("cb_pt");
constexpr uint32_t cb_rec = NAMED("cb_rec");
constexpr uint32_t cb_bs = NAMED("cb_bs");

constexpr uint32_t K_E0 = 0, K_ONES = 8, N_CONST = 9;
constexpr uint32_t BF16_TILE = 2048, F32_TILE = 4096;
constexpr uint32_t NEG_BF16 = 0xF149;         // -1.0e30 (bf16)
constexpr uint32_t NEG_F32 = 0xF149F2CAu;     // -1.0e30 (fp32)

FORCE_INLINE uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t tidx(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

void kernel_main() {
    const uint32_t nu = get_arg_val<uint32_t>(0);
#if !defined(COMPILE_FOR_TRISC)
    const InterleavedAddrGen<true> cntg{.bank_base_address = carg(5), .page_size = 64};
#endif

#if defined(COMPILE_FOR_NCRISC)
    // ============================================================ NCRISC: Q, K|V rows, masks
    {
        const InterleavedAddrGen<true> cg{.bank_base_address = carg(6), .page_size = BF16_TILE};
        cb_reserve_back(cb_const, N_CONST);
        const uint32_t l1 = get_write_ptr(cb_const);
        for (uint32_t i = 0; i < N_CONST; ++i) {
            noc_async_read(cg.get_noc_addr(i), l1 + i * BF16_TILE, BF16_TILE);
        }
        const uint32_t pt_bytes = carg(2);
        const InterleavedAddrGen<true> pg{.bank_base_address = carg(1), .page_size = pt_bytes};
        noc_async_read(pg.get_noc_addr(0), get_write_ptr(cb_pt), pt_bytes);
        // mask tiles: rows 16..31 stay 0 (E never selects them)
        volatile tt_l1_ptr uint32_t* bm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_bm));
        for (uint32_t i = 0; i < 4 * BF16_TILE / 4; ++i) {
            bm[i] = 0;
        }
        noc_async_read_barrier();
        cb_push_back(cb_const, N_CONST);
    }
    volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_pt));
    const InterleavedAddrGen<true> qg{.bank_base_address = carg(3), .page_size = BF16_TILE};
    const InterleavedAddrGen<true> recg{.bank_base_address = carg(4), .page_size = CAP * 8};
    const InterleavedAddrGen<true> kvg{.bank_base_address = carg(0), .page_size = 1024};
    const uint32_t rec = get_write_ptr(cb_rec);  // 256 records staged + 64 B count
    volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec);
    for (uint32_t i = 0; i < nu; ++i) {
        const uint32_t u = get_arg_val<uint32_t>(1 + i);
        noc_async_read(cntg.get_noc_addr(u), rec + 2048, 64);
        noc_async_read_barrier();
        const uint32_t n = rw[512];
        cb_reserve_back(cb_meta, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = n;
        cb_push_back(cb_meta, 1);
        if (n == 0) {
            continue;
        }
        cb_reserve_back(cb_q, 64);
        const uint32_t lq = get_write_ptr(cb_q);
        for (uint32_t t = 0; t < 64; ++t) {
            noc_async_read(qg.get_noc_addr(u * 64 + t), lq + t * BF16_TILE, BF16_TILE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, 64);
        const uint32_t nkt = (n + 31) / 32;
        for (uint32_t kt = 0; kt < nkt; ++kt) {
            if (kt % 8 == 0) {  // next 256 records
                noc_async_read(recg.get_noc_addr(u, kt * 256), rec, 2048);
                noc_async_read_barrier();
            }
            const uint32_t r0 = (kt % 8) * 32;
            const uint32_t nr = (n - kt * 32) < 32 ? (n - kt * 32) : 32;
            cb_reserve_back(cb_kvrm, 16);
            const uint32_t lk = get_write_ptr(cb_kvrm);
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t L = rw[2 * (r0 + r)];
                noc_async_read(kvg.get_noc_addr(pt[L >> 5] * 32 + (L & 31)), lk + r * 1024, 1024);
            }
            for (uint32_t r = nr; r < 32; ++r) {  // padding rows: zeros (masked; K|V garbage could be NaN)
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lk + r * 1024);
                for (uint32_t k = 0; k < 256; ++k) {
                    z[k] = 0;
                }
            }
            if (KPU == 1 || kt % 2 == 0) {  // mask tiles in pairs (TRISC pops 2 per update: no index past the CB end)
                cb_reserve_back(cb_bm, 2);
            }
            volatile tt_l1_ptr uint16_t* b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                get_write_ptr(cb_bm) + (KPU == 1 ? 0 : (kt % 2) * BF16_TILE));
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t qb = c < nr ? rw[2 * (r0 + c) + 1] : 0;
                for (uint32_t q = 0; q < 16; ++q) {
                    b[tidx(q, c)] = ((qb >> q) & 1u) ? 0 : NEG_BF16;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_kvrm, 16);
            if (KPU == 1 || kt % 2 == 1 || kt + 1 == nkt) {
                cb_push_back(cb_bm, 2);
            }
        }
    }

#elif defined(COMPILE_FOR_BRISC)
    // ============================================================ BRISC: outputs
    const InterleavedAddrGen<true> og{.bank_base_address = carg(7), .page_size = F32_TILE};
    const InterleavedAddrGen<true> mg{.bank_base_address = carg(8), .page_size = F32_TILE};
    const InterleavedAddrGen<true> lg{.bank_base_address = carg(9), .page_size = F32_TILE};
    const uint32_t bs = get_write_ptr(cb_bs);  // [0, 4K) zero tile, [4K, 8K) -1e30 tile, [8K, 8K + 64) count
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs);
        for (uint32_t k = 0; k < 1024; ++k) {
            z[k] = 0;
            z[1024 + k] = NEG_F32;
        }
    }
    volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs + 8192);
    for (uint32_t i = 0; i < nu; ++i) {
        const uint32_t u = get_arg_val<uint32_t>(1 + i);
        noc_async_read(cntg.get_noc_addr(u), bs + 8192, 64);
        noc_async_read_barrier();
        const uint32_t n = cw[0];
        for (uint32_t rt = 0; rt < 8; ++rt) {
            const uint32_t row = u * 8 + rt;
            if (n == 0) {
                for (uint32_t d = 0; d < 8; ++d) {
                    noc_async_write(bs, og.get_noc_addr(row * 8 + d), F32_TILE);
                }
                noc_async_write(bs + 4096, mg.get_noc_addr(row), F32_TILE);
                noc_async_write(bs, lg.get_noc_addr(row), F32_TILE);
                noc_async_write_barrier();
                continue;
            }
            cb_wait_front(cb_out, 10);
            const uint32_t src = get_read_ptr(cb_out);
            for (uint32_t d = 0; d < 8; ++d) {
                noc_async_write(src + d * F32_TILE, og.get_noc_addr(row * 8 + d), F32_TILE);
            }
            noc_async_write(src + 8 * F32_TILE, mg.get_noc_addr(row), F32_TILE);
            noc_async_write(src + 9 * F32_TILE, lg.get_noc_addr(row), F32_TILE);
            noc_async_write_barrier();
            cb_pop_front(cb_out, 10);
        }
    }

#elif defined(COMPILE_FOR_TRISC)
    // ============================================================ TRISC: flash attention per unit
    // DST[0] += acc[t] * corr (column broadcast), all fp32: acc (cb_o / cb_l) and corr are unpacked to DEST
    // (UnpackToDestFp32), multiplied and added on the SFPU. The FPU path (mul_tiles_bcast_cols with acc_to_dest) read
    // the fp32 accumulators through SrcA as tf32 on every update: O and l lost ~3.5e-4 each per update, unequally
    // (sp_t11: l x0.975 after 68 updates, O/l gain up to 1.009 per unit). O and l now take the same multiplier.
    auto rescale = [&](uint32_t acc_cb, uint32_t t) {
        reconfig_data_format_srca(acc_cb);
        copy_init(acc_cb);
        copy_tile(acc_cb, t, 1);
        reconfig_data_format_srca(cb_corr);
        unary_bcast_init<BroadcastType::COL>(cb_corr);
        unary_bcast<BroadcastType::COL>(cb_corr, 0, 2);
        unary_bcast_uninit<BroadcastType::COL>(cb_corr);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    };
    compute_kernel_hw_startup(cb_q, cb_kv, cb_s);
    cb_wait_front(cb_const, N_CONST);
    for (uint32_t ui = 0; ui < nu; ++ui) {
        cb_wait_front(cb_meta, 1);
        const uint32_t n = read_tile_value(cb_meta, 0, 0);
        cb_pop_front(cb_meta, 1);
        if (n == 0) {
            continue;
        }
        const uint32_t nkt = (n + 31) / 32;
        cb_wait_front(cb_q, 64);
        for (uint32_t c0 = 0; c0 < nkt; c0 += KPU) {
            const bool first = (c0 == 0);
            const uint32_t nc = (nkt - c0) < KPU ? (nkt - c0) : KPU;
            // tilize [32 rows x 512] per key tile i -> K tiles 16 i + 0..7, V tiles 16 i + 8..15
            reconfig_data_format_srca(cb_kvrm);
            pack_reconfig_data_format(cb_kv);
            // (always 32 K|V tiles, 2 mask tiles, 4 S tiles, 2 P tiles per update, so that no LLK tile index runs
            // past a CB end: they do not wrap)
            tilize_init(cb_kvrm, 16, cb_kv);
            cb_reserve_back(cb_kv, 32);
            for (uint32_t i = 0; i < nc; ++i) {
                cb_wait_front(cb_kvrm, 16);
                // tilize_block packs out of order at output_tile_index + t: tile 16 i explicitly (the default 0 made
                // the second key tile of an update overwrite the first, leaving stale L1 in tiles 16..31: job sp_t10)
                tilize_block(cb_kvrm, 16, cb_kv, 0, 16 * i);
                cb_pop_front(cb_kvrm, 16);
            }
            cb_push_back(cb_kv, 32);
            tilize_uninit(cb_kvrm, cb_kv);
            cb_wait_front(cb_kv, 32);
            cb_wait_front(cb_bm, 2);
            for (uint32_t rt = 0; rt < 8; ++rt) {
                // S_i = Q_rt K_i^T + E_rt Bm_i as hi = tf32(S_i) (tile 2i) and lo = S_i - hi (tile 2i + 1)
                pack_reconfig_data_format(cb_s);
                cb_reserve_back(cb_s, 4);
                for (uint32_t i = 0; i < nc; ++i) {
                    reconfig_data_format(cb_kv, cb_q);
                    matmul_init(cb_q, cb_kv, 1);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 8; ++k) {
                        matmul_tiles(cb_q, cb_kv, rt * 8 + k, 16 * i + k, 0);
                    }
                    reconfig_data_format(cb_bm, cb_const);
                    matmul_init(cb_const, cb_bm, 0);
                    matmul_tiles(cb_const, cb_bm, K_E0 + rt, i, 0);
                    copy_dest_values_init();
                    copy_dest_values<DataFormat::Float32>(0, 1);
                    MATH((ncf_sfpu::round_srcb_init()));
                    MATH((ncf_sfpu::round_tf32_tile(1)));
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(1, cb_s, 2 * i);
                    pack_tile(0, cb_s, 2 * i + 1);
                    tile_regs_release();
                }
                cb_push_back(cb_s, 4);
                cb_wait_front(cb_s, 4);
                // cm = rowmax(hi)
                reconfig_data_format(cb_s, cb_const);
                pack_reconfig_data_format(cb_cm);
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_const, cb_cm);
                cb_reserve_back(cb_cm, 1);
                tile_regs_acquire();
                for (uint32_t i = 0; i < nc; ++i) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_const, 2 * i, K_ONES, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_cm, 0);
                tile_regs_release();
                reduce_uninit();
                cb_push_back(cb_cm, 1);
                cb_wait_front(cb_cm, 1);
                // m_new = max(m, cm) -> cb_m (ring, back) and cb_mn (this row tile); corr = exp(m - m_new)
                cb_reserve_back(cb_m, 1);
                cb_reserve_back(cb_mn, 1);
                if (first) {
                    reconfig_data_format_srca(cb_cm);
                    pack_reconfig_data_format(cb_m);
                    copy_init(cb_cm);
                    tile_regs_acquire();
                    copy_tile(cb_cm, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_m);
                    pack_tile(0, cb_mn);
                    tile_regs_release();
                } else {
                    reconfig_data_format_srca(cb_m);
                    pack_reconfig_data_format(cb_m);
                    cb_reserve_back(cb_corr, 1);
                    copy_init(cb_m);
                    tile_regs_acquire();
                    copy_tile(cb_m, 0, 0);
                    copy_init(cb_cm);
                    copy_tile(cb_cm, 0, 1);
                    binary_max_tile_init();
                    binary_max_tile(0, 1, 1);
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 0);
                    exp_tile_init();
                    exp_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(1, cb_m);
                    pack_tile(1, cb_mn);
                    pack_reconfig_data_format(cb_corr);
                    pack_tile(0, cb_corr);
                    tile_regs_release();
                    cb_push_back(cb_corr, 1);
                    cb_pop_front(cb_m, 1);  // this row tile's old max
                }
                cb_push_back(cb_m, 1);
                cb_push_back(cb_mn, 1);
                cb_pop_front(cb_cm, 1);
                cb_wait_front(cb_mn, 1);
                // P = exp((hi - m) + lo)
                pack_reconfig_data_format(cb_p);
                cb_reserve_back(cb_p, 2);
                for (uint32_t i = 0; i < nc; ++i) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_s, cb_mn);
                    sub_bcast_cols_init(cb_s, cb_mn);
                    sub_tiles_bcast_cols(cb_s, cb_mn, 2 * i, 0, 0);
                    reconfig_data_format_srca(cb_s);
                    copy_init(cb_s);
                    copy_tile(cb_s, 2 * i + 1, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    exp_tile_init();
                    exp_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_p, i);
                    tile_regs_release();
                }
                cb_push_back(cb_p, 2);
                cb_pop_front(cb_s, 4);
                cb_pop_front(cb_mn, 1);
                cb_wait_front(cb_p, 2);
                // l = l * corr + P x ONES (ring: front = this row tile's old l)
                reconfig_data_format(cb_const, cb_p);
                pack_reconfig_data_format(cb_l);
                cb_reserve_back(cb_l, 1);
                matmul_init(cb_p, cb_const, 0);
                tile_regs_acquire();
                for (uint32_t i = 0; i < nc; ++i) {
                    matmul_tiles(cb_p, cb_const, i, K_ONES, 0);
                }
                if (!first) {  // l = P x ONES + l_old * corr, in fp32 on the SFPU (see rescale())
                    cb_wait_front(cb_corr, 1);
                    rescale(cb_l, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_l, 0);
                tile_regs_release();
                cb_push_back(cb_l, 1);
                if (!first) {
                    cb_pop_front(cb_l, 1);
                }
                // O = O * corr + P V (ring: front 8 tiles = this row tile's old O)
                reconfig_data_format(cb_kv, cb_p);
                pack_reconfig_data_format(cb_o);
                cb_reserve_back(cb_o, 8);
                matmul_init(cb_p, cb_kv, 0);
                for (uint32_t d = 0; d < 8; ++d) {
                    if (!first && d) {
                        reconfig_data_format(cb_kv, cb_p);
                        matmul_init(cb_p, cb_kv, 0);
                    }
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nc; ++i) {
                        matmul_tiles(cb_p, cb_kv, i, 16 * i + 8 + d, 0);
                    }
                    if (!first) {
                        rescale(cb_o, d);
                        reconfig_data_format(cb_kv, cb_p);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_o, d);
                    tile_regs_release();
                }
                cb_push_back(cb_o, 8);
                if (!first) {
                    cb_pop_front(cb_o, 8);
                    cb_pop_front(cb_corr, 1);
                }
                cb_pop_front(cb_p, 2);
            }
            cb_pop_front(cb_kv, 32);
            cb_pop_front(cb_bm, 2);
        }
        cb_pop_front(cb_q, 64);
        // outputs per row tile: O (8), m, l -> cb_out (BRISC)
        cb_wait_front(cb_o, 64);
        cb_wait_front(cb_m, 8);
        cb_wait_front(cb_l, 8);
        pack_reconfig_data_format(cb_out);
        for (uint32_t rt = 0; rt < 8; ++rt) {
            cb_reserve_back(cb_out, 10);
            for (uint32_t d0 = 0; d0 < 10; d0 += 4) {  // 4 tiles per DST round (fp32 DST, half sync)
                const uint32_t nd = (10 - d0) < 4 ? (10 - d0) : 4;
                tile_regs_acquire();
                for (uint32_t jj = 0; jj < nd; ++jj) {
                    const uint32_t d = d0 + jj;
                    const uint32_t cb = d < 8 ? cb_o : (d == 8 ? cb_m : cb_l);
                    reconfig_data_format_srca(cb);
                    copy_init(cb);
                    copy_tile(cb, d < 8 ? d : 0, jj);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t jj = 0; jj < nd; ++jj) {
                    pack_tile(jj, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, 10);
            cb_pop_front(cb_o, 8);
            cb_pop_front(cb_m, 1);
            cb_pop_front(cb_l, 1);
        }
    }
#endif
}
