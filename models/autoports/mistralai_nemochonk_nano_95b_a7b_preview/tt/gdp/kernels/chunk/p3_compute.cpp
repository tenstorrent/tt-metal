// Chunked GDP prefill, phase 3 (parallel over (head, chunk) items): with the chunk-start state S^T_c,
// U = U0 - W S^T_c, O = Gamma * (Qn S^T_c) + ((Qn Kn^T) * E) U  (the outputs at each token's last sub-step; rows
// of K, W, U0 t-major as in phase 1).
// Runtime arg 0: items on this core.
#include "chunk_compute.h"
#include "chunk_cbs.h"
using namespace gc;
using namespace gcb;
constexpr uint32_t cb_hi8 = cb_n, cb_lo8 = cb_inv, cb_un = cb_toff, cb_qk = cb_kb, cb_o = cb_vb, cb_qn = cb_tmp2;

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_k, cb_c, cb_kn);
    cb_wait_front(cb_c, N_CONST);
    for (uint32_t it = 0; it < items; ++it) {
        // Gamma_t = exp(G_t); E_s[t, c] = exp(G_t - G of row 32 s + c) where that row is at or before t's last
        // sub-step (mask Q_s)
        GC_ZONE("c3-item");
        {
        GC_ZONE("c3-gate");
        cb_wait_front(cb_gx, GX_P3);
        acq();
        cp_init(cb_gx);
        copy_tile(cb_gx, GX3_GC, 0);
        sexp(0);
        commit(1);
        packn(cb_g, 0, 1);
        rel();
        for (uint32_t s = 0; s < 3; ++s) {
            decay_tile(cb_gx, GX3_GC, GX3_GR + s, cb_c, C_Q0 + s, cb_c, 0xFF, cb_d);
        }
        cb_pop_front(cb_gx, GX_P3);
        }
        {
        GC_ZONE("c3-norm");

#if GC_EXPT == 4  // timing experiment: no norm / transpose work
        cb_wait_front(cb_k, 12);
        cb_pop_front(cb_k, 12);
        cb_reserve_back(cb_kt, 12);
        cb_push_back(cb_kt, 12);
        cb_wait_front(cb_q, 4);
        cb_pop_front(cb_q, 4);
        cb_reserve_back(cb_qn, 4);
        cb_push_back(cb_qn, 4);
#else
        cb_wait_front(cb_k, 12);
        l2norm_rows(cb_k, 3, cb_c, cb_tmp, cb_rs, cb_kn, 0);
        cb_pop_front(cb_k, 12);
        cb_wait_front(cb_kn, 12);
        transpose_n(cb_kn, 12, cb_kt);
        cb_pop_front(cb_kn, 12);
        cb_wait_front(cb_q, 4);
        l2norm_rows(cb_q, 1, cb_c, cb_tmp, cb_rs, cb_qn, F_QSCALE);
        cb_pop_front(cb_q, 4);
#endif

        }
        {
        GC_ZONE("c3-u");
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
            mm_init_lo(cb_w, cb_lo8);
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t r = (i0 + i) / 2, vt = (i0 + i) % 2;
                for (uint32_t kt = 0; kt < 4; ++kt) {
                    matmul_lo(cb_w, cb_lo8, r * 4 + kt, kt * 2 + vt, i);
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

        }
        {
        GC_ZONE("c3-qk");
        // QK_j = (Qn Kn_j^T) * Dt
        cb_wait_front(cb_qn, 4);
        cb_wait_front(cb_kt, 12);
        cb_wait_front(cb_d, 3);
        acq();
        mm_init(cb_qn, cb_kt);
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_qn, cb_kt, kt, j * 4 + kt, j);
            }
        }
        for (uint32_t j = 0; j < 3; ++j) {
            rmul(cb_d, j, j);
        }
        commit(3);
        packn(cb_qk, 0, 3);
        rel();
        cb_pop_front(cb_kt, 12);
        cb_pop_front(cb_d, 3);

        }
        {
        GC_ZONE("c3-o");
        // O_vt = Gamma * (Qn S) + sum_j QK_j U_{j, vt}
        cb_wait_front(cb_qk, 3);
        cb_wait_front(cb_un, 6);
        cb_wait_front(cb_g, 1);
        acq();
        mm_init(cb_qn, cb_hi8);
        for (uint32_t vt = 0; vt < 2; ++vt) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_qn, cb_hi8, kt, kt * 2 + vt, vt);
            }
        }
        mm_init_lo(cb_qn, cb_lo8);
        for (uint32_t vt = 0; vt < 2; ++vt) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_lo(cb_qn, cb_lo8, kt, kt * 2 + vt, vt);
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
        cb_pop_front(cb_qn, 4);
        cb_pop_front(cb_hi8, 8);
        cb_pop_front(cb_lo8, 8);
        }
    }
}
