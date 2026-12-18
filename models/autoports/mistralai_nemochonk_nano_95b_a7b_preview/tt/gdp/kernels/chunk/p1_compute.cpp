// Chunked GDP prefill, phase 1 (parallel over (head, chunk) items): the chunk's WY factors W, U0 and its transfer
// pair A = Gamma_L I - K~^T W, B = K~^T U0 (tt/gdp/chunked_ref.py, rows in j-major blocks r = j*32 + t).
// Runtime arg 0: items on this core.
#include "chunk_compute.h"
#include "chunk_cbs.h"

using namespace gc;
using namespace gcb;

// out[r, c] (3x3 tiles) = (init ? cb_init[r, c] : 0) + sum_s a[r, s] @ b[s, c]  ->  cb_out (9 tiles, row major)
ALWI void mm33(uint32_t a, uint32_t b, uint32_t cb_init, uint32_t cb_out) {
    for (uint32_t i0 = 0; i0 < 9; i0 += 3) {
        acq();
        if (cb_init != 0xFF) {
            cp_init(cb_init);
            for (uint32_t i = 0; i < 3; ++i) {
                copy_tile(cb_init, i0 + i, i);
            }
        }
        mm_init(a, b);
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t r = (i0 + i) / 3, c = (i0 + i) % 3;
            for (uint32_t s = 0; s < 3; ++s) {
                matmul_tiles(a, b, r * 3 + s, s * 3 + c, i);
            }
        }
        commit(3);
        packn(cb_out, 0, 3);
        rel();
    }
}

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_k, cb_c, cb_kn);
    cb_wait_front(cb_c, N_CONST);
    for (uint32_t it = 0; it < items; ++it) {
        {
        DeviceZoneScopedN("c1-gate");
        // ---- gates (reader: exact G tiles, beta broadcast): G, Gamma = exp(G), ratn = -exp(G_L - G),
        // GLI = exp(G_L) I -> cb_g; Dt -> cb_d
        cb_wait_front(cb_gx, 3);
        acq();
        cp_init(cb_gx);
        copy_tile(cb_gx, 0, 0);  // G
        copy_tile(cb_gx, 0, 1);
        copy_tile(cb_gx, 2, 2);  // G_L
        copy_tile(cb_gx, 2, 3);
        sexp(1);                 // Gamma
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 2);  // G_L - G
        sexp(2);
        smul(2, F_MINUS1);       // ratn
        sexp(3);
        rmul(cb_c, C_I, 3);      // GLI
        commit(4);
        packn(cb_g, 0, 4);
        rel();
        decay_matrix(cb_gx, cb_c, cb_d);
        cb_pop_front(cb_gx, 3);
        }
        {
        DeviceZoneScopedN("c1-norm");
        // ---- K rows normalized, transposed
        cb_wait_front(cb_k, 12);
        l2norm_rows(cb_k, 3, cb_c, cb_tmp, cb_rs, cb_kn, 0);
        cb_wait_front(cb_kn, 12);
        transpose_n(cb_kn, 12, cb_kt);
        cb_wait_front(cb_kt, 12);
        cb_wait_front(cb_d, 1);
        cb_wait_front(cb_b, 3);
        cb_wait_front(cb_g, 4);

        }
        {
        DeviceZoneScopedN("c1-gram");
        // ---- P = -N, N[j, j'] = B_j * (Kn_j Kn_j'^T) * Dt * mask(j, j')
        for (uint32_t i0 = 0; i0 < 9; i0 += 3) {
            acq();
            mm_init(cb_kn, cb_kt);
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t j = (i0 + i) / 3, jp = (i0 + i) % 3;
                for (uint32_t kt = 0; kt < 4; ++kt) {
                    matmul_tiles(cb_kn, cb_kt, j * 4 + kt, jp * 4 + kt, i);
                }
            }
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t j = (i0 + i) / 3, jp = (i0 + i) % 3;
                rmul(cb_d, 0, i);
                rmul(cb_b, j, i);
                rmul(cb_c, jp < j ? C_TRIL : C_TRIS, i);
                smul(i, F_MINUS1);
            }
            commit(3);
            packn(cb_pa, 0, 3);
            rel();
        }
        cb_pop_front(cb_kt, 12);
        // T = I + P
        cb_wait_front(cb_pa, 9);
        for (uint32_t i0 = 0; i0 < 9; i0 += 3) {
            acq();
            cp_init(cb_pa);
            for (uint32_t i = 0; i < 3; ++i) {
                copy_tile(cb_pa, i0 + i, i);
            }
            for (uint32_t i = 0; i < 3; ++i) {
                if ((i0 + i) % 4 == 0) {
                    radd(cb_c, C_I, i);
                }
            }
            commit(3);
            packn(cb_ta, 0, 3);
            rel();
        }
        }
        // doubling: P <- P^2, T <- T + T P   (T = (I - P0)^-1 after 6 rounds: 2^7 > 96)
        uint32_t p = cb_pa, pn = cb_pb, t = cb_ta, tn = cb_tb;
        {
        DeviceZoneScopedN("c1-dbl");
        for (uint32_t r = 0; r < 6; ++r) {
            cb_wait_front(p, 9);
            mm33(p, p, 0xFF, pn);
            cb_pop_front(p, 9);
            cb_wait_front(pn, 9);
            cb_wait_front(t, 9);
            mm33(t, pn, t, tn);
            cb_pop_front(t, 9);
            uint32_t x = p;
            p = pn;
            pn = x;
            x = t;
            t = tn;
            tn = x;
        }
        cb_pop_front(p, 9);
        cb_wait_front(t, 9);

        }
        {
        DeviceZoneScopedN("c1-wu");
        // ---- W = T diag(b Gamma) K, U0 = T diag(b) V
        emul_n(cb_b, 3, cb_g, 1, 3, cb_tmp2);  // b_j * Gamma
        cb_wait_front(cb_tmp2, 3);
        emul_n(cb_kn, 12, cb_tmp2, 0, 4, cb_kb);
        cb_pop_front(cb_tmp2, 3);
        cb_wait_front(cb_v, 6);
        emul_n(cb_v, 6, cb_b, 0, 2, cb_vb);
        cb_wait_front(cb_kb, 12);
        cb_wait_front(cb_vb, 6);
        for (uint32_t i0 = 0; i0 < 12; i0 += 4) {
            acq();
            mm_init(t, cb_kb);
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t r = (i0 + i) / 4, kt = (i0 + i) % 4;
                for (uint32_t j = 0; j < 3; ++j) {
                    matmul_tiles(t, cb_kb, r * 3 + j, j * 4 + kt, i);
                }
            }
            commit(4);
            packn(cb_w, 0, 4);
            packn(cb_wo, 0, 4);
            rel();
        }
        for (uint32_t i0 = 0; i0 < 6; i0 += 3) {
            acq();
            mm_init(t, cb_vb);
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t r = (i0 + i) / 2, vt = (i0 + i) % 2;
                for (uint32_t j = 0; j < 3; ++j) {
                    matmul_tiles(t, cb_vb, r * 3 + j, j * 2 + vt, i);
                }
            }
            commit(3);
            packn(cb_u, 0, 3);
            packn(cb_uo, 0, 3);
            rel();
        }
        cb_pop_front(t, 9);
        cb_pop_front(cb_kb, 12);
        cb_pop_front(cb_vb, 6);
        cb_pop_front(cb_v, 6);
        cb_pop_front(cb_k, 12);

        }
        {
        DeviceZoneScopedN("c1-ab");
        // ---- K~neg = Kn * ratn, transposed; A = GLI (diag tiles) + K~neg^T W; B = -(K~neg^T U0)
        emul_n(cb_kn, 12, cb_g, 2, 12, cb_kb);  // reuse cb_kb for K~neg
        cb_pop_front(cb_kn, 12);
        cb_wait_front(cb_kb, 12);
        transpose_n(cb_kb, 12, cb_kt);  // tile j*4+m = (K~neg_{j,m})^T
        cb_pop_front(cb_kb, 12);
        cb_wait_front(cb_kt, 12);
        cb_wait_front(cb_w, 12);
        cb_wait_front(cb_u, 6);
        for (uint32_t m = 0; m < 4; ++m) {
            acq();
            cp_init(cb_g);
            copy_tile(cb_g, 3, m);  // GLI on the diagonal tile (m, m)
            mm_init(cb_kt, cb_w);
            for (uint32_t k = 0; k < 4; ++k) {
                for (uint32_t j = 0; j < 3; ++j) {
                    matmul_tiles(cb_kt, cb_w, j * 4 + m, j * 4 + k, k);
                }
            }
            commit(4);
            packn(cb_a, 0, 4);
            rel();
        }
        for (uint32_t m0 = 0; m0 < 4; m0 += 2) {
            acq();
            mm_init(cb_kt, cb_u);
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t m = m0 + i / 2, vt = i % 2;
                for (uint32_t j = 0; j < 3; ++j) {
                    matmul_tiles(cb_kt, cb_u, j * 4 + m, j * 2 + vt, i);
                }
            }
            for (uint32_t i = 0; i < 4; ++i) {
                smul(i, F_MINUS1);
            }
            commit();
            packn(cb_bo, 0, 4);
            rel();
        }
        cb_pop_front(cb_kt, 12);
        cb_pop_front(cb_w, 12);
        cb_pop_front(cb_u, 6);
        cb_pop_front(cb_g, 4);
        cb_pop_front(cb_b, 3);
        cb_pop_front(cb_d, 1);
        }
    }
}
