// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GDN decode stage (tt/mk/gdn_stage.py; layouts in gdn_common.hpp, math in gdn_sfpu.hpp). One core runs the items
// (user b, local v-head `head`) for b = b0, b0 + bstep, ... (nb items), one item at a time:
//   BRISC  gdn_reader<C>: head constants once; per item: the 16 state tiles, the conv record, the in_proj row pieces
//          (q, k of k-head head / 2; v, z, a, b of the head) scattered into the compact VEC tile; writes the new conv
//          record (old slots 1, 2 + current input) back to DRAM from L1.
//   TRISC  gdn_compute<C>: prologue (conv, silu, g, beta) + recurrence + gated norm in DST (fp32), per item:
//          W1 prologue / prep / pass 1 / mid; W2..W5 pass 2 per key tile -> CB_ST (4 tiles each); W6 norm -> CB_ON.
//   NCRISC gdn_writer<C>: state tiles back in place; the item's bf16 output row (128 values) into row b of the head's
//          4 column tiles of the [B, 1024] output (face-row writes: L1 output recommended); hand-off signal at the end.
// Config C (builder-emitted struct of static constexpr members):
//   CB_VEC (fp32, 2 pages), CB_CONV (fp32, 4), CB_HC (fp32, 2), CB_S (fp32, 32), CB_VEC2 (fp32, 1), CB_DELTA (fp32, 1),
//   CB_ST (fp32, 4..16), CB_ON (bf16, 4..8), CB_SCR (any, >= 2176 B; reader scratch, never pushed)
//   IN_FP32 (in_proj row fp32, else bf16), IN_DRAM, OUT_DRAM (interleaved tensors), SCALE_BITS (1/sqrt(128)),
//   EPS_BITS (norm eps), INV_V_BITS (1/128), WAIT_SEM (int, < 0: none; reader waits for >= wait_count before the
//   first in_proj read, then resets), SIGNAL_SEM (int, < 0: none; writer increments it on each consumer at the end).
// Every fp32 CB the compute unpacks must be UnpackToDestFp32.
#pragma once

#include <cstdint>

#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_common.hpp"

// GDN_ABL (timing ablations only, results invalid): 1 no SFPU math, 2 no pass1/pass2, 4 no reader scatter,
// 8 no state DMA (reader + writer)
#ifndef GDN_ABL
#define GDN_ABL 0
#endif
// GDN_TS (timeline probe): wall-clock stamps into CB_TS (words: reader 0.., compute pack thread 32.., writer 64..);
// the standalone writer dumps the page to a DRAM row per core
#if defined(GDN_TS)
#define GDN_CLK() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define GDN_STAMP_DM(i) (reinterpret_cast<volatile uint32_t*>(get_write_ptr(C::CB_TS)))[(i)] = GDN_CLK()
#define GDN_STAMP_PK(i) \
    PACK(((reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(C::CB_TS).fifo_wr_ptr << 4))[(i)] = GDN_CLK()))
#else
#define GDN_STAMP_DM(i)
#define GDN_STAMP_PK(i)
#endif
#if GDN_ABL & 1
#define GDN_M(x)
#else
#define GDN_M(x) x
#endif
#if GDN_ABL & 3
#define GDN_P(x)
#else
#define GDN_P(x) x
#endif

struct GdnRt {
    uint32_t head, b0, bstep, nb;
    uint32_t in_addr, conv_addr, hc_addr, s_addr, out_addr;
    uint32_t wait_count;  // WAIT_SEM: producer increments expected
    uint32_t n_cons;      // SIGNAL_SEM: consumers
    uint32_t cons_arg0;   // runtime-arg index of the consumers' NoC (x, y) pairs
};

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#endif

#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void gdn_reader(const GdnRt& a) {
    using namespace gdn;
    if (a.nb == 0) {
        return;
    }
    constexpr uint32_t E = C::IN_FP32 ? 4 : 2;
    const auto in_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<C::IN_DRAM>(), a.in_addr, 1024 * E);
    const auto cv_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.conv_addr, REC_BYTES);
    const auto hc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.hc_addr, HC_PAGE);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.s_addr, TILE32);
    const uint32_t h = a.head;

    // zero both VEC pages once: the planes nobody writes stay finite
    {
        cb_reserve_back(C::CB_VEC, 2);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_VEC));
        for (uint32_t i = 0; i < 2 * TILE32 / 4; i++) {
            z[i] = 0;
        }
    }
    cb_reserve_back(C::CB_HC, 2);
    noc_async_read_set_trid(2);  // covered by the first item's input barrier
    noc_async_read(hc_acc.get_noc_addr(h), get_write_ptr(C::CB_HC), 2 * TILE32);
    const uint32_t scr = get_write_ptr(C::CB_SCR);
    // scatter table (host-built, gdn_layout.scatter_table) -> CB_SCR past the 33 input chunks: value v = 128 s + r of
    // segment s (q, k: key layout; v, z: u-layout) -> its VEC word; two 16-bit offsets per entry (values 2k, 2k + 1)
    noc_async_read(hc_acc.get_noc_addr(h, 2 * TILE32), scr + SCR_TAB, TAB_BYTES);
    const uint32_t* tab = reinterpret_cast<const uint32_t*>(scr + SCR_TAB);
    // input segments (128 columns each): q, k of k-head h / 2; v, z of head h
    const uint32_t seg_col[4] = {COL_Q + D * (h / 2), COL_K + D * (h / 2), COL_V + D * h, COL_Z + D * h};
    bool pushed_hc = false;
    [[maybe_unused]] bool waited = false;

    GDN_STAMP_DM(0);
    for (uint32_t j = 0; j < a.nb; j++) {
        const uint32_t b = a.b0 + j * a.bstep;
        const uint32_t item = b * NH + h;
        // trid 1: the state (bulk of the bytes, lands while the inputs are scattered)
        cb_reserve_back(C::CB_S, ST_TILES);
        const uint32_t s_l1 = get_write_ptr(C::CB_S);
        noc_async_read_set_trid(1);
        for (uint32_t t = 0; t < ((GDN_ABL & 8) ? 0 : ST_TILES); t++) {
            noc_async_read(s_acc.get_noc_addr(item * ST_TILES + t), s_l1 + t * TILE32, TILE32);
        }
        // trid 2: conv record, in_proj row pieces
        noc_async_read_set_trid(2);
        cb_reserve_back(C::CB_CONV, 2);
        const uint32_t cv = get_write_ptr(C::CB_CONV);
        noc_async_read(cv_acc.get_noc_addr(item), cv, REC_BYTES);
        if constexpr (C::WAIT_SEM >= 0) {
            if (!waited) {
                volatile tt_l1_ptr uint32_t* sem =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(C::WAIT_SEM));
                noc_semaphore_wait_min(sem, a.wait_count);
                noc_semaphore_set(sem, 0);
                waited = true;
            }
        }
        // in_proj row b: per segment 4 tiles x 2 face rows (64-B aligned chunks; chunk v / 16 holds values v), then
        // a | b (tile 96, face row 0) as chunk 32
        const uint32_t fr = (b / 16) * 2;       // face of the row's left half
        const uint32_t ro = (b % 16) * 16 * E;  // byte offset of the row in its face
        const uint32_t sub = ro & 63;           // the row inside its 64-B chunk
        for (uint32_t sg = 0; sg < 4; sg++) {
            for (uint32_t t = 0; t < 4; t++) {
                const uint32_t page = seg_col[sg] / 32 + t;
                for (uint32_t hf = 0; hf < 2; hf++) {
                    const uint32_t off = (fr + hf) * 256 * E + ro;
                    noc_async_read(in_acc.get_noc_addr(page, off & ~63u), scr + ((sg * 4 + t) * 2 + hf) * 64, 64);
                }
            }
        }
        noc_async_read(in_acc.get_noc_addr(COL_A / 32, (fr * 256 * E + ro) & ~63u), scr + 32 * 64, 64);
        noc_async_read_barrier_with_trid(2);
        noc_async_read_set_trid(0);
        GDN_STAMP_DM(1 + 3 * (j & 7));
        if (!pushed_hc) {
            cb_push_back(C::CB_HC, 2);
            pushed_hc = true;
        }
        cb_reserve_back(C::CB_VEC, 1);
        const uint32_t vec_l1 = get_write_ptr(C::CB_VEC);
        uint32_t* vec = reinterpret_cast<uint32_t*>(vec_l1);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(scr + sub);
        if constexpr (!(GDN_ABL & 4)) {
            if constexpr (E == 2) {
                for (uint32_t c = 0; c < 32; c++) {  // chunk c: 16 bf16 values = 8 words
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; w++) {
                        const uint32_t x = src[c * 16 + w], t = tab[c * 8 + w];
                        vec[t & 0xFFFF] = x << 16;
                        vec[t >> 16] = x & 0xFFFF0000u;
                    }
                }
            } else {
                for (uint32_t c = 0; c < 32; c++) {  // chunk c: 16 fp32 values
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; w++) {
                        const uint32_t t = tab[c * 8 + w];
                        vec[t & 0xFFFF] = src[c * 16 + 2 * w];
                        vec[t >> 16] = src[c * 16 + 2 * w + 1];
                    }
                }
            }
        }
        {
            auto value = [&](uint32_t w) -> uint32_t {
                if constexpr (E == 4) {
                    return src[32 * 16 + w];
                } else {
                    return static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(src + 32 * 16)[w]) << 16;
                }
            };
            const uint32_t av = value((COL_A % 32) + h), bv = value((COL_B % 32) + h);
            for (uint32_t t = 0; t < 32; t++) {
                vec[plane_off(VA, t)] = av;
                vec[plane_off(VB, t)] = bv;
            }
        }
        asm volatile("" ::: "memory");
        // new conv record = old slots 1, 2 (CONV planes 12..35) + current input (VEC q, k planes 0..7; v 12..15)
        noc_async_write(cv + 12 * 128, cv_acc.get_noc_addr(item, 0), 24 * 128);
        noc_async_write(vec_l1, cv_acc.get_noc_addr(item, 24 * 128), 8 * 128);
        noc_async_write(vec_l1 + VV * 128, cv_acc.get_noc_addr(item, 32 * 128), 4 * 128);
        cb_push_back(C::CB_VEC, 1);
        cb_push_back(C::CB_CONV, 2);
        GDN_STAMP_DM(2 + 3 * (j & 7));
        noc_async_read_barrier_with_trid(1);
        GDN_STAMP_DM(3 + 3 * (j & 7));
        cb_push_back(C::CB_S, ST_TILES);
        noc_async_writes_flushed();
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
}
#endif  // COMPILE_FOR_BRISC

#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void gdn_writer(const GdnRt& a) {
    using namespace gdn;
    if (a.nb != 0) {
        const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.s_addr, TILE32);
        const auto o_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<C::OUT_DRAM>(), a.out_addr, TILE16);
        GDN_STAMP_DM(64);
        for (uint32_t j = 0; j < a.nb; j++) {
            const uint32_t b = a.b0 + j * a.bstep;
            const uint32_t item = b * NH + a.head;
            for (uint32_t mi = 0; mi < 4; mi++) {
                cb_wait_front(C::CB_ST, 4);
                const uint32_t rp = get_read_ptr(C::CB_ST);
                for (uint32_t ni = 0; ni < ((GDN_ABL & 8) ? 0 : 4); ni++) {
                    noc_async_write(rp + ni * TILE32, s_acc.get_noc_addr(item * ST_TILES + mi * 4 + ni), TILE32);
                }
                noc_async_writes_flushed();
                cb_pop_front(C::CB_ST, 4);
            }
            cb_wait_front(C::CB_ON, 4);
            const uint32_t rp = get_read_ptr(C::CB_ON);
            for (uint32_t t = 0; t < 4; t++) {
                for (uint32_t f = 0; f < 2; f++) {
                    noc_async_write(
                        rp + t * TILE16 + f * 512,
                        o_acc.get_noc_addr(a.head * 4 + t, ((b / 16) * 2 + f) * 512 + (b % 16) * 32),
                        32);  // fmt: skip
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(C::CB_ON, 4);
            GDN_STAMP_DM(65 + (j & 31));
        }
        noc_async_write_barrier();
        GDN_STAMP_DM(127);
    }
    if constexpr (C::SIGNAL_SEM >= 0) {
        const uint32_t sem = get_semaphore(C::SIGNAL_SEM);
        for (uint32_t i = 0; i < a.n_cons; i++) {
            const uint32_t x = get_arg_val<uint32_t>(a.cons_arg0 + 2 * i),
                           y = get_arg_val<uint32_t>(a.cons_arg0 + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
        }
    }
}
#endif  // COMPILE_FOR_NCRISC

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_sfpu.hpp"

namespace gdn_detail {
template <int A, int B>
ALWI void bcast(uint32_t mi) {
    switch (mi) {
        case 0:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (0, A, B), 0, VectorMode::RC_custom))));
            break;
        case 1:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (1, A, B), 0, VectorMode::RC_custom))));
            break;
        case 2:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (2, A, B), 0, VectorMode::RC_custom))));
            break;
        default:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (3, A, B), 0, VectorMode::RC_custom))));
            break;
    }
}
template <int A>
ALWI void bcast1(uint32_t mi) {
    switch (mi) {
        case 0:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (0, A), 0, VectorMode::RC_custom))));
            break;
        case 1:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (1, A), 0, VectorMode::RC_custom))));
            break;
        case 2:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (2, A), 0, VectorMode::RC_custom))));
            break;
        default:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (3, A), 0, VectorMode::RC_custom))));
            break;
    }
}
}  // namespace gdn_detail

// nb items; the caller ran compute_kernel_hw_startup (any fp32 CBs) before the first stage
template <class C>
FORCE_INLINE void gdn_compute(uint32_t nb) {
    namespace v = ckernel::sfpu::gdnv;
    using namespace ckernel;
    if (nb == 0) {
        return;
    }
    cb_wait_front(C::CB_HC, 2);
    GDN_STAMP_PK(32);
    for (uint32_t it = 0; it < nb; it++) {
        // ---- W1: prologue, prep, pass 1, mid
        cb_wait_front(C::CB_VEC, 1);
        cb_wait_front(C::CB_CONV, 2);
        cb_wait_front(C::CB_S, gdn::ST_TILES);
        cb_reserve_back(C::CB_VEC2, 1);
        cb_reserve_back(C::CB_DELTA, 1);
        tile_regs_acquire();
        copy_init(C::CB_CONV);
        copy_tile(C::CB_CONV, 0, 0);
        copy_tile(C::CB_CONV, 1, 1);
        copy_init(C::CB_HC);
        copy_tile(C::CB_HC, 0, 2);
        copy_tile(C::CB_HC, 1, 3);
        copy_init(C::CB_VEC);
        copy_tile(C::CB_VEC, 0, 4);
        MATH((SFPU_UNARY_INIT(unused)));
        GDN_M(
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pre, 0, VectorMode::RC_custom))));
        GDN_M(MATH(
            (SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_prep, (C::SCALE_BITS), 0, VectorMode::RC_custom))));
        for (uint32_t mi = 0; mi < 4; mi++) {
            copy_init(C::CB_S);
            for (uint32_t ni = 0; ni < 4; ni++) {
                copy_tile(C::CB_S, mi * 4 + ni, ni);
            }
            MATH((SFPU_UNARY_INIT(unused)));
            gdn_detail::bcast<v::VK, v::VQ>(mi);
            if (mi == 0) {
                GDN_P(MATH(
                    (SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pass1, (true), 0, VectorMode::RC_custom))));
            } else {
                GDN_P(MATH(
                    (SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pass1, (false), 0, VectorMode::RC_custom))));
            }
        }
        GDN_M(
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_mid, 0, VectorMode::RC_custom))));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(4, C::CB_VEC2);
        pack_tile(7, C::CB_DELTA);
        tile_regs_release();
        GDN_STAMP_PK(33 + 3 * (it & 7));
        cb_push_back(C::CB_VEC2, 1);
        cb_push_back(C::CB_DELTA, 1);
        cb_pop_front(C::CB_VEC, 1);
        cb_pop_front(C::CB_CONV, 2);

        // ---- W2..W5: pass 2 per key tile -> CB_ST
        cb_wait_front(C::CB_VEC2, 1);
        cb_wait_front(C::CB_DELTA, 1);
        for (uint32_t mi = 0; mi < 4; mi++) {
            cb_reserve_back(C::CB_ST, 4);
            tile_regs_acquire();
            copy_init(C::CB_S);
            for (uint32_t ni = 0; ni < 4; ni++) {
                copy_tile(C::CB_S, mi * 4 + ni, ni);
            }
            copy_init(C::CB_VEC2);
            copy_tile(C::CB_VEC2, 0, 4);
            copy_init(C::CB_DELTA);
            copy_tile(C::CB_DELTA, 0, 7);
            MATH((SFPU_UNARY_INIT(unused)));
            GDN_M(MATH((
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_masks, 0, VectorMode::RC_custom))));
            gdn_detail::bcast1<v::VKN>(mi);
            GDN_P(MATH((
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pass2, 0, VectorMode::RC_custom))));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t ni = 0; ni < 4; ni++) {
                pack_tile(ni, C::CB_ST);
            }
            tile_regs_release();
            cb_push_back(C::CB_ST, 4);
        }
        cb_pop_front(C::CB_S, gdn::ST_TILES);
        GDN_STAMP_PK(34 + 3 * (it & 7));

        // ---- W6: gated norm -> CB_ON (bf16)
        cb_reserve_back(C::CB_ON, 4);
        tile_regs_acquire();
        copy_init(C::CB_DELTA);
        copy_tile(C::CB_DELTA, 0, 7);
        copy_init(C::CB_VEC2);
        copy_tile(C::CB_VEC2, 0, 4);
        copy_init(C::CB_HC);
        copy_tile(C::CB_HC, 0, 5);
        MATH((SFPU_UNARY_INIT(unused)));
        GDN_M(MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, gdn_norm, (C::EPS_BITS, C::INV_V_BITS), 0, VectorMode::RC_custom))));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::CB_ON);
        for (uint32_t ni = 0; ni < 4; ni++) {
            pack_tile(ni, C::CB_ON);
        }
        pack_reconfig_data_format(C::CB_ST);
        tile_regs_release();
        GDN_STAMP_PK(35 + 3 * (it & 7));
        cb_push_back(C::CB_ON, 4);
        cb_pop_front(C::CB_VEC2, 1);
        cb_pop_front(C::CB_DELTA, 1);
    }
    cb_pop_front(C::CB_HC, 2);
}
#endif  // COMPILE_FOR_TRISC
