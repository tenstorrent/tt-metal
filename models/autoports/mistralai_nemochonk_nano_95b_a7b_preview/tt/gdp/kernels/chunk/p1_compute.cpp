// Chunked GDP prefill, phase 1 (parallel over (head, chunk) items): the chunk's WY factors W, U0 and its transfer
// pair A = Gamma_L I - K~^T W, B = K~^T U0 (tt/gdp/chunked_ref.py chunked_t). Rows are t-major (r = 3t + j), so
// the sub-step order is the row order and T = (I + N)^-1 is block lower triangular in 32-row tiles: the diagonal
// tiles are inverted by recursive halving (stable), the others by block forward substitution. K is not normalized
// as a tensor: Kn = diag(rk) K with rk = 1 / |k_r| from the diagonal of the raw Gram matrix, so rk enters as row /
// column factors of N, of the W factor diag(b Gamma rk) and of the K~ factor diag(ratn rk).
// Runtime arg 0: items on this core.
#include "chunk_compute.h"
#include "chunk_cbs.h"

using namespace gc;
using namespace gcb;

// lower tile (i, s) -> index in cb_d / cb_n (chunk_cbs.h)
constexpr uint32_t lt(uint32_t i, uint32_t s) { return i == s ? i : (i == 1 ? 3 : (s == 0 ? 4 : 5)); }
// T tile (i, s), s <= i: (cb, index)
ALWI uint32_t t_cb(uint32_t i, uint32_t s) { return i == s ? cb_inv : cb_toff; }
ALWI uint32_t t_ix(uint32_t i, uint32_t s) { return i == s ? i : (i == 1 ? 0 : (s == 1 ? 1 : 2)); }

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_k, cb_c, cb_tmp);
    cb_wait_front(cb_c, N_CONST);
    // -M_k (k = 2 .. 16) for the recursive inverse: its correction term then accumulates onto a copy of Inv_k in DST
    acq();
    cp_init(cb_c);
    for (uint32_t l = 0; l < 4; ++l) {
        copy_tile(cb_c, C_M1 + 1 + l, l);
    }
    for (uint32_t l = 0; l < 4; ++l) {
        smul(l, F_MINUS1);
    }
    commit();
    packn(cb_negm, 0, 4);
    rel();
    cb_wait_front(cb_negm, 4);
    for (uint32_t it = 0; it < items; ++it) {
        {
            GC_ZONE("c1-norm");
            // Dr_i = rsqrt((K_i K_i^T) * I + eps) * I (raw bf16 K, exact products): diag(rk); rk by row = Dr_i J, by
            // column J Dr_i (one nonzero per sum: exact) -> cb_rs; b * rk by row -> cb_br
            cb_wait_front(cb_k, 12);
            acq();
            mm_init(cb_k, cb_k, 1);
            for (uint32_t i = 0; i < 3; ++i) {
                for (uint32_t kt = 0; kt < 4; ++kt) {
                    matmul_tiles(cb_k, cb_k, i * 4 + kt, i * 4 + kt, i);
                }
            }
            for (uint32_t i = 0; i < 3; ++i) {
                rmul(cb_c, C_I, i);  // off-diagonal Gram entries may be negative: zero them before the rsqrt
            }
            for (uint32_t i = 0; i < 3; ++i) {
                sadd(i, F_EPS_L2);
            }
            rsqrt_tile_init();
            for (uint32_t i = 0; i < 3; ++i) {
                rsqrt_tile(i);
            }
            for (uint32_t i = 0; i < 3; ++i) {
                rmul(cb_c, C_I, i);
            }
            commit(3);
            packn(cb_tmp, 0, 3);
            rel();
            cb_wait_front(cb_tmp, 3);
            for (uint32_t side = 0; side < 2; ++side) {
                acq();
                if (side == 0) {
                    mm_init(cb_tmp, cb_c);
                    for (uint32_t i = 0; i < 3; ++i) {
                        matmul_tiles(cb_tmp, cb_c, i, C_J, i);
                    }
                } else {
                    mm_init(cb_c, cb_tmp);
                    for (uint32_t i = 0; i < 3; ++i) {
                        matmul_tiles(cb_c, cb_tmp, C_J, i, i);
                    }
                }
                commit();
                packn(cb_rs, 0, 3);
                rel();
            }
            cb_pop_front(cb_tmp, 3);
            cb_wait_front(cb_rs, 6);
            cb_wait_front(cb_b, 3);
            emul_n(cb_b, 3, cb_rs, 0, 1, cb_br);
        }
        {
            GC_ZONE("c1-gate");
            // Gamma_i = exp(G), ratn_i = -exp(G_L - G), GLI = exp(G_L) I -> cb_g (7); F per lower tile -> cb_d (6)
            cb_wait_front(cb_gx, GX_P1);
            cb_wait_front(cb_br, 3);
            acq();
            cp_init(cb_gx);
            for (uint32_t i = 0; i < 3; ++i) {
                copy_tile(cb_gx, GX_GC + i, i);
            }
            for (uint32_t i = 0; i < 3; ++i) {
                GC_SFPU((ckernel::sfpu::gc_gexp<0, false, false, 0, 0, false, true>), i);  // tf32(exp(G))
            }
            tile_regs_commit();
            tile_regs_wait();
            packn(cb_g, 0, 3);
            rel();
            acq();
            cp_init(cb_gx);
            copy_tile(cb_gx, GX_GL, 3);
            for (uint32_t i = 0; i < 3; ++i) {
                copy_tile(cb_gx, GX_GC + i, i);
            }
            // tf32(-exp(G_L - G)): tile i, G_L in tile 3
            GC_SFPU((ckernel::sfpu::gc_gexp<3, true, false, 0, 0, true, true>), 0);
            GC_SFPU((ckernel::sfpu::gc_gexp<2, true, false, 0, 0, true, true>), 1);
            GC_SFPU((ckernel::sfpu::gc_gexp<1, true, false, 0, 0, true, true>), 2);
            tile_regs_commit();
            tile_regs_wait();
            packn(cb_g, 0, 3);
            rel();
            acq();
            cp_init(cb_gx);
            copy_tile(cb_gx, GX_GL, 0);
            sexp(0);
            rmul(cb_c, C_I, 0);
            commit(1);
            packn(cb_g, 0, 1);
            rel();
            // F_is = (b rk)_r rk_r' exp(G_r - G_r') * (r' < r): diagonal tiles strictly lower, the others all below
            for (uint32_t i = 0; i < 3; ++i) {
                decay_tile_fused(cb_gx, GX_GC + i, GX_GR + i, cb_c, C_TRIS, cb_br, i, cb_d, cb_rs, 3 + i);
            }
            decay_tile_fused(cb_gx, GX_GC + 1, GX_GR + 0, cb_c, 0xFF, cb_br, 1, cb_d, cb_rs, 3);  // (1,0)
            decay_tile_fused(cb_gx, GX_GC + 2, GX_GR + 0, cb_c, 0xFF, cb_br, 2, cb_d, cb_rs, 3);  // (2,0)
            decay_tile_fused(cb_gx, GX_GC + 2, GX_GR + 1, cb_c, 0xFF, cb_br, 2, cb_d, cb_rs, 4);  // (2,1)
            cb_pop_front(cb_gx, GX_P1);
        }
        {
            GC_ZONE("c1-gram");
            // N_is = (K_i K_s^T) * F_is for the 6 lower tiles (raw K; the norms are in F)
            cb_wait_front(cb_d, 6);
            for (uint32_t g0 = 0; g0 < 6; g0 += 3) {
                acq();
                mm_init(cb_k, cb_k, 1);
                for (uint32_t x = 0; x < 3; ++x) {
                    const uint32_t n = g0 + x;  // lower tile index
                    const uint32_t i = n < 3 ? n : (n == 3 ? 1 : 2), s = n < 3 ? n : (n == 5 ? 1 : 0);
                    for (uint32_t kt = 0; kt < 4; ++kt) {
                        matmul_tiles(cb_k, cb_k, i * 4 + kt, s * 4 + kt, x);
                    }
                }
                for (uint32_t x = 0; x < 3; ++x) {
                    rmul(cb_d, g0 + x, x);
                }
                commit(3);
                packn(cb_n, 0, 3);
                rel();
            }
            cb_pop_front(cb_d, 6);
        }
        {
            GC_ZONE("c1-inv");
            cb_wait_front(cb_n, 6);
            // diagonal tiles: Inv_2 = I - N * M_1; Inv_2k = Inv_k - Inv_k (N * M_k) Inv_k for k = 2 .. 16
            acq();
            emul_init(cb_n, cb_c);
            for (uint32_t i = 0; i < 3; ++i) {
                mul_tiles(cb_n, cb_c, i, C_M1, i);
            }
            // N is tf32 and the masks 0 / 1: N * M_1 and I - N * M_1 (zero diagonal) are exact, no rounding
            reconfig_data_format(cb_c, cb_c);
            sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_c);
            for (uint32_t i = 0; i < 3; ++i) {
                sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_c, C_I, i);
            }
            commit();
            packn(cb_inv, 0, 3);
            rel();
            for (uint32_t l = 1; l < 5; ++l) {
                cb_wait_front(cb_inv, 3);
                acq();
                emul_init(cb_n, cb_negm);
                for (uint32_t i = 0; i < 3; ++i) {
                    mul_tiles(cb_n, cb_negm, i, l - 1, i);  // -N * M_k
                }
                commit();  // exact (mask product)
                packn(cb_ob, 0, 3);
                rel();
                cb_wait_front(cb_ob, 3);
                acq();
                mm_init(cb_inv, cb_ob);
                for (uint32_t i = 0; i < 3; ++i) {
                    matmul_tiles(cb_inv, cb_ob, i, i, i);
                }
                commit(3);
                packn(cb_xb, 0, 3);
                rel();
                cb_pop_front(cb_ob, 3);
                cb_wait_front(cb_xb, 3);
                acq();
                cp_init(cb_inv);
                for (uint32_t i = 0; i < 3; ++i) {
                    copy_tile(cb_inv, i, i);  // Inv_k (tf32: exact)
                }
                mm_init(cb_xb, cb_inv);
                for (uint32_t i = 0; i < 3; ++i) {
                    matmul_tiles(cb_xb, cb_inv, i, i, i);  // += (Inv_k (-N * M_k)) Inv_k
                }
                commit(3);
                packn(cb_inv, 0, 3);
                rel();
                cb_pop_front(cb_xb, 3);
                cb_pop_front(cb_inv, 3);
            }
            {
            GC_ZONE("c1-inv-off");
            cb_wait_front(cb_inv, 3);
            // off-diagonal: T10 = -T11 (N10 T00), T21 = -T22 (N21 T11), T20 = -T22 (N20 T00 + N21 T10)
            acq();
            mm_init(cb_n, cb_inv);
            matmul_tiles(cb_n, cb_inv, lt(1, 0), 0, 0);
            matmul_tiles(cb_n, cb_inv, lt(2, 1), 1, 1);
            matmul_tiles(cb_n, cb_inv, lt(2, 0), 0, 2);
            commit(3);
            packn(cb_xb, 0, 3);
            rel();
            cb_wait_front(cb_xb, 3);
            acq();
            mm_init(cb_inv, cb_xb);
            matmul_tiles(cb_inv, cb_xb, 1, 0, 0);
            matmul_tiles(cb_inv, cb_xb, 2, 1, 1);
            smul(0, F_MINUS1);
            smul(1, F_MINUS1);
            commit(2);
            packn(cb_toff, 0, 2);  // T10, T21
            rel();
            cb_wait_front(cb_toff, 2);
            acq();
            cp_init(cb_xb);
            copy_tile(cb_xb, 2, 0);  // N20 T00 (tf32-exact)
            mm_init(cb_n, cb_toff);
            matmul_tiles(cb_n, cb_toff, lt(2, 1), 0, 0);
            commit(1);
            packn(cb_ob, 0, 1);  // Z
            rel();
            cb_pop_front(cb_xb, 3);
            cb_wait_front(cb_ob, 1);
            acq();
            mm_init(cb_inv, cb_ob);
            matmul_tiles(cb_inv, cb_ob, 2, 0, 0);
            smul(0, F_MINUS1);
            commit(1);
            packn(cb_toff, 0, 1);  // T20
            rel();
            cb_pop_front(cb_ob, 1);
            cb_wait_front(cb_toff, 3);
            cb_pop_front(cb_n, 6);
            }
        }
        {
            GC_ZONE("c1-wu");
            // W = T diag(b Gamma) Kn, U0 = T diag(b) V (T lower: row tile i sums s <= i)
            cb_wait_front(cb_g, 7);
            {
            GC_ZONE("c1-wu-e");
            emul_n(cb_br, 3, cb_g, 0, 1, cb_tmp2);  // b * rk * Gamma per row tile
            cb_wait_front(cb_tmp2, 3);
            emul_n(cb_k, 12, cb_tmp2, 0, 4, cb_kb);
            cb_pop_front(cb_tmp2, 3);
            cb_wait_front(cb_v, 6);
            emul_n(cb_v, 6, cb_b, 0, 2, cb_vb);
            cb_pop_front(cb_v, 6);
            }
            cb_wait_front(cb_kb, 12);
            cb_wait_front(cb_vb, 6);
            for (uint32_t i = 0; i < 3; ++i) {
                acq();
                mm_init(cb_inv, cb_kb);
                for (uint32_t kt = 0; kt < 4; ++kt) {
                    for (uint32_t s = 0; s <= i; ++s) {
                        matmul_tiles(t_cb(i, s), cb_kb, t_ix(i, s), s * 4 + kt, kt);
                    }
                }
                commit(4);
                packn(cb_w, 0, 4);
                packn(cb_wo, 0, 4);
                rel();
            }
            for (uint32_t i0 = 0; i0 < 6; i0 += 2) {
                const uint32_t i = i0 / 2;
                acq();
                mm_init(cb_inv, cb_vb);
                for (uint32_t vt = 0; vt < 2; ++vt) {
                    for (uint32_t s = 0; s <= i; ++s) {
                        matmul_tiles(t_cb(i, s), cb_vb, t_ix(i, s), s * 2 + vt, vt);
                    }
                }
                commit(2);
                packn(cb_u, 0, 2);
                packn(cb_uo, 0, 2);
                rel();
            }
            cb_pop_front(cb_inv, 3);
            cb_pop_front(cb_toff, 3);
            cb_pop_front(cb_kb, 12);
            cb_pop_front(cb_vb, 6);
            cb_pop_front(cb_b, 3);
            cb_pop_front(cb_br, 3);
        }
        {
            GC_ZONE("c1-ab");
            // K~neg_i = K_i * (rk ratn)_i, transposed; A = GLI (diagonal tiles) + K~neg^T W; B = -(K~neg^T U0)
            {
            GC_ZONE("c1-ab-t");
            emul_n(cb_rs, 3, cb_g, 3, 1, cb_tmp2);
            cb_wait_front(cb_tmp2, 3);
            emul_n(cb_k, 12, cb_tmp2, 0, 4, cb_kb);
            cb_pop_front(cb_tmp2, 3);
            cb_pop_front(cb_k, 12);
            cb_pop_front(cb_rs, 6);
            cb_wait_front(cb_kb, 12);
            transpose_n(cb_kb, 12, cb_kt);  // tile i*4+m = (K~neg_{i,m})^T
            cb_pop_front(cb_kb, 12);
            }
            cb_wait_front(cb_kt, 12);
            cb_wait_front(cb_w, 12);
            cb_wait_front(cb_u, 6);
            for (uint32_t m = 0; m < 4; ++m) {
                acq();
                cp_init(cb_g);
                copy_tile(cb_g, 6, m);  // GLI on the diagonal tile (m, m)
                mm_init(cb_kt, cb_w);
                for (uint32_t k = 0; k < 4; ++k) {
                    for (uint32_t i = 0; i < 3; ++i) {
                        matmul_tiles(cb_kt, cb_w, i * 4 + m, i * 4 + k, k);
                    }
                }
                commit(4);
                packn(cb_a, 0, 4);
                rel();
            }
            for (uint32_t m0 = 0; m0 < 4; m0 += 2) {
                acq();
                mm_init(cb_kt, cb_u);
                for (uint32_t x = 0; x < 4; ++x) {
                    const uint32_t m = m0 + x / 2, vt = x % 2;
                    for (uint32_t i = 0; i < 3; ++i) {
                        matmul_tiles(cb_kt, cb_u, i * 4 + m, i * 2 + vt, x);
                    }
                }
                for (uint32_t x = 0; x < 4; ++x) {
                    smul(x, F_MINUS1);
                }
                commit();
                packn(cb_bo, 0, 4);
                rel();
            }
            cb_pop_front(cb_kt, 12);
            cb_pop_front(cb_w, 12);
            cb_pop_front(cb_u, 6);
            cb_pop_front(cb_g, 7);
        }
    }
}
