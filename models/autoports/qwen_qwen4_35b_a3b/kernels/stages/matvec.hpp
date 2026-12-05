// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage: weight-streaming matvec y[B, N] = x[B, K] @ W[K, N] on the reader cores (tt/mk/matvec.py is the host
// side; contract: doc/MK_DESIGN.md).
//
// Work split ("stream-K"): W is cut into units = one K tile row of a group of NC output columns (NC tiles); unit
// u = g * KT + k (group g, K tile k). Reader r owns units [u0, u1) (an even split of all units), stored contiguously
// in its DRAM bank in unit order. A reader's range is a list of segments (one group each); a segment that holds
// k = 0 .. KT-1 is complete; a group split between readers is finished by its OWNER (the reader holding its k = 0,
// always the owner's last segment) after the other readers (CONTRIBUTORS, always their first segment) sent their fp32
// partial (NC = 1 whenever any group is split).
//
//   BRISC  (mv_stream):  the reader's weight tiles in chunks of CH tiles into the format's ring (qmk_common.hpp)
//   TRISC  (mv_compute): per segment, matmul_block (ct = NC) over its K tiles accumulated in DST (fp32); complete ->
//                        packed to CB_OUT (output format); contributor -> packed fp32 to CB_PART; owner -> packed
//                        fp32 to CB_OWN, re-read + the partials from CB_INBOX (exact fp32 SFPU adds), to CB_OUT
//   NCRISC (mv_io):      x hand-off (the x epoch semaphore), partial send to the owner's inbox, inbox hand-off,
//                        output tiles to the destinations, destination semaphores
#pragma once

#include <cstdint>
#include <type_traits>

// X_PRE (optional const, Matvec x_pre; default absent = 0): the matvec's x is not an x_land epoch but h =
// silu(sum_g d_g / 4) (bf16) of the GR W_down partials that land in L1 (CB_D, fp32 [TR, 32] tiles, tile g ND + k):
// the NCRISC waits for the W_down writers (D_SEM >= D_TGT) and hands CB_D to the compute, which forms the KT x tiles
// in CB_X (a static per-reader CB) before the matmuls (GR "mid on the W_up readers", tt/mk/gr_stage.py QMK_GR_MIDRD)
namespace qmk_mv {
template <class C, class = void>
struct x_pre : std::false_type {};
template <class C>
struct x_pre<C, std::void_t<decltype(C::X_PRE)>> : std::bool_constant<(C::X_PRE != 0)> {};
}  // namespace qmk_mv

#if defined(COMPILE_FOR_BRISC)
// ---------------------------------------------------------------------------------------------------------------
// weight streamer. C: CB_W, TB (tile bytes), CAP (ring tiles), CH (chunk tiles), MAXTX, STRIDE (bytes between the
// starts of consecutive chunks of this reader in its bank: CH * TB contiguous, rpb * CH * TB chunk-interleaved), RT.
// runtime args at RT: bank, vc, weight address (bank-local byte address of this reader's first tile), tiles
template <class C>
FORCE_INLINE void mv_stream() {
    const uint32_t bank = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t vc = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t addr = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t tiles = get_arg_val<uint32_t>(C::RT + 3);
    const uint64_t dram = get_noc_addr_from_bank_id<true>(bank, 0);
    uint32_t src = addr;
    for (uint32_t t = 0; t < tiles; t += C::CH) {
        const uint32_t n = tiles - t < C::CH ? tiles - t : C::CH;
        qmk::stream_chunk<C::CB_W, C::TB, C::CAP, C::MAXTX>(dram, src, n, vc);
        src += C::STRIDE;
    }
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// ---------------------------------------------------------------------------------------------------------------
// activation / output mover. C: X_WAIT (1: first stage of an x epoch: wait for it and hand it to the compute),
// X_SEM, X_EPOCH, CB_X, XCAP, CB_PART, CB_OUT, CB_INBOX, RED_SEM, PART_TB, OUT_TB, NC, KT, OUT_MODE (0: DRAM
// interleaved tensor, page = tile; 1: L1 destinations), NDEST, DEST_SEM, RT, (OUT_MODE 0) CT = TensorAccessorArgs
// offset.
// runtime args at RT: u0, u1, contributor (owner noc x, owner noc y, slot) or (0, 0, 0), owner (inbox target,
// partials) or (0, 0), then OUT_MODE 0: out address; 1: per destination (noc x, noc y, l1 address, n0, n1); 3
// (compact): the l1 address, then per destination ONE word noc x << 27 | noc y << 22 | absolute << 21 | n0 << 10 | n1:
// tiles [n0, n1) (n1 < 1024) to address + (n - n0) tb, or + n tb if absolute (OutL1.dests)
template <class C>
FORCE_INLINE void mv_io() {
    const uint32_t u0 = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t u1 = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t cx = get_arg_val<uint32_t>(C::RT + 2), cy = get_arg_val<uint32_t>(C::RT + 3);
    const uint32_t cslot = get_arg_val<uint32_t>(C::RT + 4);
    const uint32_t red_target = get_arg_val<uint32_t>(C::RT + 5);
    const uint32_t nred = get_arg_val<uint32_t>(C::RT + 6);
    constexpr uint32_t D0 = C::RT + 7;

    if constexpr (qmk_mv::x_pre<C>::value) {  // the W_down partials landed (every writer signals once)
        qmk::sem_wait_ge(C::D_SEM, C::D_TGT);
        cb_reserve_back(C::CB_D, C::DN);
        cb_push_back(C::CB_D, C::DN);
    } else if constexpr (C::X_WAIT) {
        qmk::sem_wait_ge(C::X_SEM, C::X_EPOCH);
        cb_reserve_back(C::CB_X, C::XCAP);
        cb_push_back(C::CB_X, C::XCAP);
    }
    uint32_t u = u0;
    while (u < u1) {
        const uint32_t g = u / C::KT, k0 = u % C::KT;
        const uint32_t gend = (g + 1) * C::KT;
        const uint32_t e = u1 < gend ? u1 : gend;  // segment [u, e)
        const bool complete = (k0 == 0) && (e == gend);
        const bool owner = (k0 == 0) && !complete;
        if (!complete && !owner) {  // contributor: the fp32 partial to the owner's inbox
            cb_wait_front(C::CB_PART, C::NC);
            const uint32_t inbox = get_local_cb_interface(C::CB_INBOX).fifo_limit -
                                   get_local_cb_interface(C::CB_INBOX).fifo_size + cslot * C::PART_TB;
            noc_async_write(get_read_ptr(C::CB_PART), get_noc_addr(cx, cy, inbox), C::NC * C::PART_TB);
            noc_async_write_barrier();
            qmk::sem_inc(cx, cy, C::RED_SEM);
            cb_pop_front(C::CB_PART, C::NC);
        } else {
            if (owner) {
                qmk::sem_wait_ge(C::RED_SEM, red_target);
                cb_reserve_back(C::CB_INBOX, nred);
                cb_push_back(C::CB_INBOX, nred);
            }
            cb_wait_front(C::CB_OUT, C::NC);
            const uint32_t src = get_read_ptr(C::CB_OUT);
            const uint32_t n_first = g * C::NC;
            if constexpr (C::OUT_MODE == 0) {
                constexpr auto oargs = TensorAccessorArgs<C::CT>();
                const auto out = TensorAccessor(oargs, get_arg_val<uint32_t>(D0), C::OUT_TB);
                for (uint32_t c = 0; c < C::NC; ++c) {
                    noc_async_write_page(n_first + c, out, src + c * C::OUT_TB);
                }
            } else if constexpr (C::OUT_MODE == 3) {  // compact: one word per destination
                const uint32_t a = get_arg_val<uint32_t>(D0);
                // GSTRIDE > 0 (kgroups, grouped dests): a dest (n0, n1) means tiles [g GSTRIDE + n0, g GSTRIDE + n1) of
                // every K group g; landing a + n tb (absolute) or packed a + (g (n1 - n0) + n % GSTRIDE - n0) tb
                const uint32_t gq = C::GSTRIDE ? n_first / C::GSTRIDE : 0;  // a column group never straddles groups
                const uint32_t nl_first = n_first - gq * C::GSTRIDE;
                for (uint32_t d = 0; d < C::NDEST; ++d) {
                    const uint32_t w = get_arg_val<uint32_t>(D0 + 1 + d);
                    const uint32_t n0 = (w >> 10) & 1023, n1 = w & 1023;
                    if (nl_first + C::NC <= n0 || nl_first >= n1) {
                        continue;
                    }
                    const uint32_t x = w >> 27, y = (w >> 22) & 31;
                    const bool ab = (w >> 21) & 1;
                    for (uint32_t c = 0; c < C::NC; ++c) {
                        const uint32_t nl = nl_first + c;
                        if (nl >= n0 && nl < n1) {
                            const uint32_t t = ab ? n_first + c : gq * (n1 - n0) + nl - n0;
                            noc_async_write(src + c * C::OUT_TB, get_noc_addr(x, y, a + t * C::OUT_TB), C::OUT_TB);
                        }
                    }
                }
            } else {
                for (uint32_t d = 0; d < C::NDEST; ++d) {
                    const uint32_t x = get_arg_val<uint32_t>(D0 + 5 * d), y = get_arg_val<uint32_t>(D0 + 5 * d + 1);
                    const uint32_t a = get_arg_val<uint32_t>(D0 + 5 * d + 2);
                    const uint32_t n0 = get_arg_val<uint32_t>(D0 + 5 * d + 3),
                                   n1 = get_arg_val<uint32_t>(D0 + 5 * d + 4);
                    for (uint32_t c = 0; c < C::NC; ++c) {
                        const uint32_t n = n_first + c;
                        if (n >= n0 && n < n1) {
                            noc_async_write(
                                src + c * C::OUT_TB, get_noc_addr(x, y, a + (n - n0) * C::OUT_TB), C::OUT_TB);
                        }
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(C::CB_OUT, C::NC);
        }
        u = e;
    }
    noc_async_write_barrier();
    if constexpr (C::OUT_MODE == 1) {  // every reader signals every destination once per stage
        for (uint32_t d = 0; d < C::NDEST; ++d) {
            qmk::sem_inc(get_arg_val<uint32_t>(D0 + 5 * d), get_arg_val<uint32_t>(D0 + 5 * d + 1), C::DEST_SEM);
        }
    }
    if constexpr (C::OUT_MODE == 3) {
        for (uint32_t d = 0; d < C::NDEST; ++d) {
            const uint32_t w = get_arg_val<uint32_t>(D0 + 1 + d);
            if (!((w >> 20) & 1)) {  // bit 20: an extra range of the previous core (one increment per core)
                qmk::sem_inc(w >> 27, (w >> 22) & 31, C::DEST_SEM);
            }
        }
    }
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/eltwise_unary/binop_with_scalar.h"
// ---------------------------------------------------------------------------------------------------------------
// compute. C: CB_X, XCAP, X_POP (1: last stage of the x epoch), CB_W, CAP, CH, NC, KT, FID (MathFidelity value),
// CB_OUT, CB_PART, CB_OWN, CB_INBOX, RT. runtime args at RT: u0, u1, partials (owner) or 0
namespace qmk_mv {
// matmul_block_init / matmul_block with the stage's math fidelity F (api/compute/matmul.h, BH dynamic throttling)
template <MathFidelity F>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, 1)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, ct, 1)));
    MATH((throttled_mop_status = 0));
}
template <MathFidelity F>
ALWI void mm_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, 1, 1)));
#ifdef TRISC_MATH
    if (*(throttle_ptr) % 2) {
        if (throttled_mop_status != 1) {
            llk_math_matmul_init<F, MM_THROTTLE_MAX>(in0, in1, 0, ct, 1);
            throttled_mop_status = 1;
        }
        llk_math_matmul<F, MM_THROTTLE_MAX>(0, ct, 1);
    } else {
        if (throttled_mop_status != 0) {
            llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, ct, 1);
            throttled_mop_status = 0;
        }
        llk_math_matmul<F, MM_THROTTLE>(0, ct, 1);
    }
#endif
}
// X_PRE: CB_X tile k = bf16(silu((d_0 + .. + d_{DG-1}) / 4)) of CB_D tiles g ND + k (fp32 DST, exact adds in order)
template <class C>
ALWI void x_pre_compute() {
    cb_wait_front(C::CB_D, C::DN);
    cb_reserve_back(C::CB_X, C::KT);
    reconfig_full_operand_srca(C::CB_D);
    pack_reconfig_data_format<true>(C::CB_X);
    for (uint32_t k = 0; k < C::KT; ++k) {
        tile_regs_acquire();
        copy_init(C::CB_D);
        copy_tile(C::CB_D, k, 0);
        if constexpr (C::DG > 1) {
            for (uint32_t g = 1; g < C::DG; ++g) {
                copy_init(C::CB_D);
                copy_tile(C::CB_D, g * C::ND + k, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3E800000u);  // x 0.25
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, C::CB_X);
        tile_regs_release();
    }
    cb_push_back(C::CB_X, C::KT);
    cb_pop_front(C::CB_D, C::DN);
}
}  // namespace qmk_mv

template <class C>
FORCE_INLINE void mv_compute() {
    constexpr auto F = static_cast<MathFidelity>(C::FID);
    const uint32_t u0 = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t u1 = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t nred = get_arg_val<uint32_t>(C::RT + 2);

    if constexpr (qmk_mv::x_pre<C>::value) {
        qmk_mv::x_pre_compute<C>();
        if constexpr (C::REINIT != 0) {  // the same unpack-to-DST + SFPU -> matmul sequence as the owner reduction
            if constexpr (C::REINIT & 1) {
                UNPACK((tensix_sync()));
                UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(C::CB_W, C::CB_X)));
            }
            if constexpr (C::REINIT & 2) {
                MATH((tensix_sync()));
                MATH((llk_math_hw_configure<DST_ACCUM_MODE>(C::CB_W, C::CB_X)));
            }
            if constexpr (C::REINIT & 4) {
                PACK((tensix_sync()));
                PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(C::CB_OUT)));
                PACK((llk_pack_init<PackMode::Default>(C::CB_OUT)));
            }
        }
    }
    reconfig_full_operand<SrcOrder::Reverse>(C::CB_X, C::CB_W);  // + tile geometry (tiny x tiles)
    qmk_mv::mm_init<F>(C::CB_X, C::CB_W, C::NC);
    cb_wait_front(C::CB_X, C::XCAP);
    uint32_t u = u0, k0 = 0;
    bool open = false;
    [[maybe_unused]] bool owned = false;  // REINIT: this core ran the owner reduction
    while (u < u1) {
        const uint32_t n = (u1 - u) * C::NC < C::CH ? (u1 - u) * C::NC : C::CH;
        uint32_t slot;
        const uint32_t skip = qmk::ring_take(C::CB_W, C::CAP, n, slot);
        cb_wait_front(C::CB_W, skip + n);
        if (skip) {  // drop the skipped tail first: the read pointer wraps to the ring base (tile indices never wrap)
            cb_pop_front(C::CB_W, skip);
        }
        for (uint32_t i = 0; i < n; i += C::NC, ++u) {
            const uint32_t k = u % C::KT;
            if (!open) {
                tile_regs_acquire();
                open = true;
                k0 = k;
            }
            // K groups (Matvec kgroups): virtual column group g * NC belongs to K group g * NC / XG_NT (x offset)
            const uint32_t xk = k + (u / C::KT) * C::NC / C::XG_NT * C::KT;
            qmk_mv::mm_block<F>(C::CB_X, C::CB_W, xk, i, C::NC);
            if (k == C::KT - 1 || u == u1 - 1) {  // end of a segment
                open = false;
                const bool complete = (k0 == 0) && (k == C::KT - 1);
                // complete -> CB_OUT; contributor -> fp32 partial in CB_PART (-> NCRISC); owner -> fp32 partial in
                // CB_OWN, re-read by its own unpacker below: a matmul DST tile and an unpacked tiny tile need not share
                // a DST layout, so the reduction only adds unpacked tiles)
                const uint32_t cb = complete ? C::CB_OUT : (k0 == 0 ? C::CB_OWN : C::CB_PART);
                tile_regs_commit();
                cb_reserve_back(cb, C::NC);
                tile_regs_wait();
                pack_reconfig_data_format<true>(cb);  // CB_OUT: [TR, 32]; CB_PART / CB_OWN: [>= 16, 32]
                for (uint32_t c = 0; c < C::NC; ++c) {
                    pack_tile(c, cb);
                }
                tile_regs_release();
                cb_push_back(cb, C::NC);
                if (!complete && k0 == 0) {  // owner (NC == 1, always the last segment): + the contributors' partials
                    cb_wait_front(C::CB_OWN, 1);
                    cb_wait_front(C::CB_INBOX, nred);
                    reconfig_full_operand_srca(C::CB_OWN);
                    pack_reconfig_data_format<true>(C::CB_OUT);
                    // SFPU adds on rows 0-15 only when the partials are [16, 32] (TR <= 16); one init per op kind
                    constexpr VectorMode VM = C::PTR == 16 ? VectorMode::R : VectorMode::RC;
                    tile_regs_acquire();
                    copy_init(C::CB_OWN);
                    copy_tile(C::CB_OWN, 0, 0);
                    for (uint32_t j0 = 0; j0 < nred; j0 += 3) {  // up to 3 partials in dst 1..3 per round
                        const uint32_t m = nred - j0 < 3 ? nred - j0 : 3;
                        copy_init(C::CB_INBOX);
                        for (uint32_t j = 0; j < m; ++j) {
                            copy_tile(C::CB_INBOX, j0 + j, 1 + j);
                        }
                        add_binary_tile_init();
                        for (uint32_t j = 0; j < m; ++j) {
                            add_binary_tile(0, 1 + j, 0, VM);
                        }
                    }
                    tile_regs_commit();
                    cb_reserve_back(C::CB_OUT, 1);
                    tile_regs_wait();
                    pack_tile(0, C::CB_OUT);
                    tile_regs_release();
                    cb_push_back(C::CB_OUT, 1);
                    cb_pop_front(C::CB_INBOX, nred);
                    cb_pop_front(C::CB_OWN, 1);
                    owned = true;
                }
            }
        }
        cb_pop_front(C::CB_W, n);
    }
    if constexpr (C::REINIT != 0) {
        // rpb 4 bisect (QMK_MV_REINIT): after the owner reduction (unpack-to-dest copies + SFPU adds) re-run the
        // hardware configure of the selected units, as at kernel start (srcA = CB_W, srcB = CB_X: SrcOrder::Reverse).
        // Each thread first drains its own Tensix instructions (the configure writes are MMIO / cfg RMW).
        if (owned) {
            if constexpr (C::REINIT & 1) {
                UNPACK((tensix_sync()));
                UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(C::CB_W, C::CB_X)));
            }
            if constexpr (C::REINIT & 2) {
                MATH((tensix_sync()));
                MATH((llk_math_hw_configure<DST_ACCUM_MODE>(C::CB_W, C::CB_X)));
            }
            if constexpr (C::REINIT & 4) {
                PACK((tensix_sync()));
                PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(C::CB_OUT)));
                PACK((llk_pack_init<PackMode::Default>(C::CB_OUT)));
            }
        }
    }
    if constexpr (C::X_POP) {
        cb_pop_front(C::CB_X, C::XCAP);
    }
    qmk::mark(C::MARK);
}
#endif
