// Chunked GDP prefill, phase 3 (parallel over (head, chunk) items): with the chunk-start state S^T_c,
// U = U0 - W S^T_c, O = Gamma * (Qn S^T_c) + ((Qn Kn^T) * E) U  (the outputs at each token's last sub-step; rows
// of K, W, U0 t-major as in phase 1). Q and K are not normalized as tensors: Qn = diag(rq) Q, Kn = diag(rk) K with
// the inverse norms from the Gram diagonals (rq includes 128^-0.5), as row / column factors of E and Gamma.
// Runtime arg 0: items on this core.
#include "chunk_compute.h"
#include "chunk_cbs.h"
using namespace gc;
using namespace gcb;
constexpr uint32_t cb_hi8 = cb_n, cb_lo8 = cb_inv, cb_un = cb_toff, cb_qk = cb_kb, cb_o = cb_vb;

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_k, cb_c, cb_tmp);
    cb_wait_front(cb_c, N_CONST);
    for (uint32_t it = 0; it < items; ++it) {
        // diag(rk_s) = rsqrt((K_s K_s^T) * I + eps) * I (s < 3), diag(rq) the same of Q times 128^-0.5 (raw bf16
        // operands: exact products); rk_s by column = J diag(rk_s), rq by row = diag(rq) J -> cb_rs (rk 0..2, rq 3)
        cb_wait_front(cb_k, 12);
        cb_wait_front(cb_q, 4);
        acq();
        mm_init(cb_k, cb_k, 1);
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_k, cb_k, j * 4 + kt, j * 4 + kt, j);
            }
        }
        mm_init(cb_q, cb_q, 1);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            matmul_tiles(cb_q, cb_q, kt, kt, 3);
        }
        for (uint32_t d = 0; d < 4; ++d) {
            rmul(cb_c, C_I, d);  // off-diagonal Gram entries may be negative: zero them before the rsqrt
        }
        for (uint32_t d = 0; d < 4; ++d) {
            sadd(d, F_EPS_L2);
        }
        rsqrt_tile_init();
        for (uint32_t d = 0; d < 4; ++d) {
            rsqrt_tile(d);
        }
        for (uint32_t d = 0; d < 4; ++d) {
            rmul(cb_c, C_I, d);
        }
        smul(3, F_QSCALE);
        commit(4);
        packn(cb_tmp, 0, 4);
        rel();
        cb_wait_front(cb_tmp, 4);
        acq();
        mm_init(cb_c, cb_tmp);
        for (uint32_t j = 0; j < 3; ++j) {
            matmul_tiles(cb_c, cb_tmp, C_J, j, j);
        }
        mm_init(cb_tmp, cb_c);
        matmul_tiles(cb_tmp, cb_c, 3, C_J, 3);
        commit();  // one nonzero per sum: exact
        packn(cb_rs, 0, 4);
        rel();
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_rs, 4);

        // Gamma_t rq_t = exp(G_t) rq_t; E_s[t, c] = rq_t rk_c exp(G_t - G of row 32 s + c) where that row is at or
        // before t's last sub-step (mask Q_s)
        cb_wait_front(cb_gx, GX_P3);
        acq();
        cp_init(cb_gx);
        copy_tile(cb_gx, GX3_GC, 0);
        sexp(0);
        cp_init(cb_rs);
        copy_tile(cb_rs, 3, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        commit(1);
        packn(cb_g, 0, 1);
        rel();
        for (uint32_t s = 0; s < 3; ++s) {
            decay_tile(cb_gx, GX3_GC, GX3_GR + s, cb_c, C_Q0 + s, cb_rs, 3, cb_d, cb_rs, s);
        }
        cb_pop_front(cb_gx, GX_P3);

        // U = U0 - W S
        cb_wait_front(cb_w, 12);
        cb_wait_front(cb_u, 6);
        cb_wait_front(cb_hi8, 8);
        cb_wait_front(cb_lo8, 8);
        for (uint32_t i0 = 0; i0 < 6; i0 += 3) {
            acq();
            mm_init(cb_w, cb_hi8);
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t r = (i0 + i) / 2, vt = (i0 + i) % 2;
                for (uint32_t kt = 0; kt < 4; ++kt) {
                    matmul_tiles(cb_w, cb_hi8, r * 4 + kt, kt * 2 + vt, i);
                }
            }
            mm_init(cb_w, cb_lo8);
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t r = (i0 + i) / 2, vt = (i0 + i) % 2;
                for (uint32_t kt = 0; kt < 4; ++kt) {
                    matmul_tiles(cb_w, cb_lo8, r * 4 + kt, kt * 2 + vt, i);
                }
            }
            for (uint32_t i = 0; i < 3; ++i) {
                rsub(cb_u, i0 + i, i);
            }
            commit(3);
            packn(cb_un, 0, 3);
            rel();
        }
        cb_pop_front(cb_w, 12);
        cb_pop_front(cb_u, 6);

        // QK_j = (Q K_j^T) * E_j (raw Q, K; the norms are in E)
        cb_wait_front(cb_d, 3);
        acq();
        mm_init(cb_q, cb_k, 1);
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_q, cb_k, kt, j * 4 + kt, j);
            }
        }
        for (uint32_t j = 0; j < 3; ++j) {
            rmul(cb_d, j, j);
        }
        commit(3);
        packn(cb_qk, 0, 3);
        rel();
        cb_pop_front(cb_k, 12);
        cb_pop_front(cb_d, 3);

        // O_vt = (Gamma rq) * (Q S) + sum_j QK_j U_{j, vt}
        cb_wait_front(cb_qk, 3);
        cb_wait_front(cb_un, 6);
        cb_wait_front(cb_g, 1);
        acq();
        mm_init(cb_q, cb_hi8);
        for (uint32_t vt = 0; vt < 2; ++vt) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_q, cb_hi8, kt, kt * 2 + vt, vt);
            }
        }
        mm_init(cb_q, cb_lo8);
        for (uint32_t vt = 0; vt < 2; ++vt) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_q, cb_lo8, kt, kt * 2 + vt, vt);
            }
        }
        rmul(cb_g, 0, 0);
        rmul(cb_g, 0, 1);
        mm_init(cb_qk, cb_un);
        for (uint32_t vt = 0; vt < 2; ++vt) {
            for (uint32_t j = 0; j < 3; ++j) {
                matmul_tiles(cb_qk, cb_un, j, j * 2 + vt, vt);
            }
        }
#ifdef GDP_FUSE_NORM
        // the gate / RMSNorm of the output (prefill.py _finish): p = o * silu(z); p * rsqrt(mean_64(p^2) + eps) * o_norm
        cb_wait_front(cb_z, 2);
        cp_init(cb_z);
        copy_tile(cb_z, 0, 2);
        copy_tile(cb_z, 1, 3);
        silu_tile_init();
        silu_tile(2);
        silu_tile(3);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 3, 1);
        mul_binary_tile(0, 0, 2);
        mul_binary_tile(1, 1, 3);
        add_binary_tile_init();
        add_binary_tile(2, 3, 2);
        commit(3);
        packn(cb_pn, 0, 3);
        rel();
        cb_pop_front(cb_z, 2);
        cb_wait_front(cb_pn, 3);
        cb_wait_front(cb_on, 2);
        acq();
        mm_init(cb_pn, cb_c);
        matmul_tiles(cb_pn, cb_c, 2, C_J, 0);  // the 64-sum of p^2 of each token, in every column
        smul(0, F_INV64);
        sadd(0, F_EPS_RMS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        cp_init(cb_pn);
        copy_tile(cb_pn, 0, 1);
        copy_tile(cb_pn, 1, 2);
        cp_init(cb_on);
        copy_tile(cb_on, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        mul_binary_tile(2, 0, 2);
        mul_binary_tile(1, 3, 1);
        cp_init(cb_on);
        copy_tile(cb_on, 1, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);
        commit();
        packn(cb_o, 1, 2);  // bf16
        rel();
        cb_pop_front(cb_pn, 3);
        cb_pop_front(cb_on, 2);
#else
        commit();
        packn(cb_o, 0, 2);
        rel();
#endif
        cb_pop_front(cb_qk, 3);
        cb_pop_front(cb_un, 6);
        cb_pop_front(cb_g, 1);
        cb_pop_front(cb_q, 4);
        cb_pop_front(cb_rs, 4);
        cb_pop_front(cb_hi8, 8);
        cb_pop_front(cb_lo8, 8);
    }
}
