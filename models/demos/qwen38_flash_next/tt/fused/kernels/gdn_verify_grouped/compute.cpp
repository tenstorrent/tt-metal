// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// GDN verify step (tt/fused/gdn_verify.py, grouped = True), compute. kernels/gdn_verify/compute.cpp with the work units
// of one head taken as a group (the consecutive units of this core with the same (user b, head j); the reader's
// unit_group_end): per token the scalars (norms, q . k, exp(g), beta products: they depend on (b, j, t) only) are made
// once for the group, then each unit's state part (kh, qh, delta, o, the state update) in unit order. Each unit sees
// the same ops on the same values as ungrouped, so the outputs are bitwise the ungrouped kernel's. CB depths (host):
// cb_h / cb_h32 hold the group's G states, cb_hn / cb_hn32 G + 1 (each unit packs its new state while its old one is
// still read; the others' old or new ones are there too), cb_v the group's G v tiles.
//
// Never compiled or run (2026-11-27, offline); bitwise test: test_galaxy_gdn_verify.
//
// The ungrouped kernel: gdn_decode's compute
// (ttnn/cpp/ttnn/operations/transformer/gdn_decode/device/kernels/compute/gdn_decode.cpp) run `tokens` times per work
// unit (user b, head j, V-column tile vt), the state kept on chip between tokens. Per token, the same T=1 step:
//
//   rq    = scale / sqrt(q . q + eps)     rk = 1 / sqrt(k . k + eps)
//   kh    = k @ h                     qh = q @ h                     qk = q . k        (raw q and k)
//   delta = v - decay_k * kh                                          decay_k = exp(g) * rk
//   o     = decay_q * qh + bqk * delta                                decay_q = exp(g) * rq, bqk = beta * qk * rq * rk
//   h     = exp(g) * h + k^T (beta_f * delta)                         beta_f  = beta * rk
//
// with the same ops in the same order as gdn_decode, so token t's o and state are bitwise those of t + 1 single-token
// gdn_decode calls, and tokens = 1 is exactly gdn_decode's step. What differs:
// - the state of token 0 comes from the reader (cb_h / cb_h32, read at slot sel[b]); the state of token t >= 1 is the
//   one token t - 1 made, which compute packs twice: to cb_h_out (the writer puts it into slot t - 1) and to
//   cb_hn / cb_hn32 (one buffer, two views like cb_h / cb_h32: the matmul view and the fp32 unpack-to-dest view),
//   which compute reads back as token t's input. cb_hn holds 2 * Kt pages: token t packs its new state while still
//   reading the old one.
// - the per-head scalars (norms, exp(g), beta products) are made at every token: they depend on the token. gdn_decode
//   made them once per head and core, which saves nothing at this op's 1-2 units per core.
//
//
// Runtime args: 0 start_unit   1 num_units
// Named compile-time args: Kt, Vt, tokens, group, scale (fp32 bits), eps (fp32 bits), cb_* (the CB plan of
// gdn_verify.py)

#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

// Reader inputs
constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");        // Kt tiles, q in row 0
constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");        // Kt tiles, k in row 0
constexpr uint32_t cb_kc = get_named_compile_time_arg_val("cb_kc");      // Kt tiles, k in column 0
constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");        // v[vt] in row 0
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");        // g at [0,0]
constexpr uint32_t cb_beta = get_named_compile_time_arg_val("cb_beta");  // beta at [0,0]
constexpr uint32_t cb_h = get_named_compile_time_arg_val("cb_h");        // Kt state tiles at slot sel[b], matmul view
constexpr uint32_t cb_h32 = get_named_compile_time_arg_val("cb_h32");    // same tiles, fp32 view
constexpr uint32_t cb_qc = get_named_compile_time_arg_val("cb_qc");      // Kt tiles, q in column 0
// Compute's own: the state after the previous token
constexpr uint32_t cb_hn = get_named_compile_time_arg_val("cb_hn");      // Kt state tiles, matmul view
constexpr uint32_t cb_hn32 = get_named_compile_time_arg_val("cb_hn32");  // same tiles, fp32 view
// Writer outputs
constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");          // o in row 0
constexpr uint32_t cb_h_out = get_named_compile_time_arg_val("cb_h_out");  // Kt state tiles after the token
// Intermediates (as gdn_decode)
constexpr uint32_t cb_kh = get_named_compile_time_arg_val("cb_kh");              // k @ h, row 0
constexpr uint32_t cb_qh = get_named_compile_time_arg_val("cb_qh");              // q @ h, row 0
constexpr uint32_t cb_qk = get_named_compile_time_arg_val("cb_qk");              // q . k at [0,0]
constexpr uint32_t cb_decay = get_named_compile_time_arg_val("cb_decay");        // exp(g), every element
constexpr uint32_t cb_beta_f = get_named_compile_time_arg_val("cb_beta_f");      // beta * rk, every element
constexpr uint32_t cb_bqk = get_named_compile_time_arg_val("cb_bqk");            // beta * qk * rq * rk, every element
constexpr uint32_t cb_bdelta = get_named_compile_time_arg_val("cb_bdelta");      // beta * delta, row 0
constexpr uint32_t cb_sqnorm = get_named_compile_time_arg_val("cb_sqnorm");      // q . q (tile 0), k . k (tile 1)
constexpr uint32_t cb_inv_norm = get_named_compile_time_arg_val("cb_inv_norm");  // rq, rk, rq * rk
constexpr uint32_t cb_decay_k = get_named_compile_time_arg_val("cb_decay_k");    // exp(g) * rk
constexpr uint32_t cb_decay_q = get_named_compile_time_arg_val("cb_decay_q");    // exp(g) * rq

// Matmul maps in0 -> SrcB and in1 -> SrcA, so the source reconfig uses SrcOrder::Reverse.
inline void matmul_reconfig_and_init(uint32_t in0_cb, uint32_t in1_cb) {
    reconfig_data_format<SrcOrder::Reverse>(in0_cb, in1_cb);
    matmul_init(in0_cb, in1_cb);
}

inline void copy_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
}

// out = sum over kt of in0[kt] @ in1[kt]
inline void matmul_row(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t Kt) {
    CircularBuffer(out_cb).reserve_back(1);
    matmul_reconfig_and_init(in0_cb, in1_cb);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < Kt; kt++) {
        matmul_tiles(in0_cb, in1_cb, kt, kt, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    CircularBuffer(out_cb).push_back(1);
}

// The token's scalars, gdn_decode's head_start block unchanged: rq, rk, qk -> decay, beta_f, bqk, decay_k, decay_q.
inline void token_scalars(uint32_t Kt, uint32_t scale_bits, uint32_t eps_bits) {
    CircularBuffer(cb_q).wait_front(Kt);
    CircularBuffer(cb_k).wait_front(Kt);
    CircularBuffer(cb_kc).wait_front(Kt);
    CircularBuffer(cb_qc).wait_front(Kt);

    // Squared norms q . q = q @ qc and k . k = k @ kc (tiles 0 and 1 of cb_sqnorm), and qk = q @ k^T
    matmul_row(cb_q, cb_qc, cb_sqnorm, Kt);
    matmul_row(cb_k, cb_kc, cb_sqnorm, Kt);
    matmul_row(cb_q, cb_kc, cb_qk, Kt);
    CircularBuffer(cb_qc).pop_front(Kt);

    // rq = scale * rsqrt(q . q + eps), rk = rsqrt(k . k + eps), and rq * rk, broadcast to whole tiles
    CircularBuffer(cb_sqnorm).wait_front(2);
    CircularBuffer(cb_inv_norm).reserve_back(3);
    reconfig_data_format_srca(cb_sqnorm);
    unary_bcast_init<BroadcastType::SCALAR>(cb_sqnorm, cb_inv_norm);
    tile_regs_acquire();
    unary_bcast<BroadcastType::SCALAR>(cb_sqnorm, 0, 0);
    unary_bcast<BroadcastType::SCALAR>(cb_sqnorm, 1, 1);
    unary_bcast_uninit<BroadcastType::SCALAR>(cb_sqnorm);
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    add_unary_tile(1, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    rsqrt_tile(1);  // dst1 = rk
    binop_with_scalar_tile_init();
    mul_unary_tile(0, scale_bits);  // dst0 = rq
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 2);  // dst2 = rq * rk
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv_norm, 0);
    pack_tile(1, cb_inv_norm, 1);
    pack_tile(2, cb_inv_norm, 2);
    tile_regs_release();
    CircularBuffer(cb_inv_norm).push_back(3);
    CircularBuffer(cb_sqnorm).pop_front(2);

    // decay = exp(g), beta_f = beta * rk, bqk = beta * qk * rq * rk, decay_k = exp(g) * rk
    CircularBuffer(cb_inv_norm).wait_front(3);
    CircularBuffer(cb_g).wait_front(1);
    CircularBuffer(cb_beta).wait_front(1);
    CircularBuffer(cb_qk).wait_front(1);
    CircularBuffer(cb_decay).reserve_back(1);
    CircularBuffer(cb_beta_f).reserve_back(1);
    CircularBuffer(cb_bqk).reserve_back(1);
    CircularBuffer(cb_decay_k).reserve_back(1);
    reconfig_data_format_srca(cb_g);
    unary_bcast_init<BroadcastType::SCALAR>(cb_g, cb_decay);
    tile_regs_acquire();
    unary_bcast<BroadcastType::SCALAR>(cb_g, 0, 0);
    unary_bcast<BroadcastType::SCALAR>(cb_beta, 0, 1);
    unary_bcast<BroadcastType::SCALAR>(cb_qk, 0, 2);
    unary_bcast_uninit<BroadcastType::SCALAR>(cb_g);
    exp_tile_init();
    exp_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(2, 1, 2);  // dst2 = beta * qk
    copy_init(cb_inv_norm);
    copy_tile(cb_inv_norm, 2, 3);  // dst3 = rq * rk
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);  // dst2 = bqk
    copy_init(cb_inv_norm);
    copy_tile(cb_inv_norm, 1, 3);  // dst3 = rk
    mul_binary_tile_init();
    mul_binary_tile(1, 3, 1);  // dst1 = beta_f = beta * rk
    mul_binary_tile(3, 0, 3);  // dst3 = decay_k = rk * exp(g)
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_decay);
    pack_tile(1, cb_beta_f);
    pack_tile(2, cb_bqk);
    pack_tile(3, cb_decay_k);
    tile_regs_release();
    CircularBuffer(cb_decay).push_back(1);
    CircularBuffer(cb_beta_f).push_back(1);
    CircularBuffer(cb_bqk).push_back(1);
    CircularBuffer(cb_decay_k).push_back(1);
    CircularBuffer(cb_g).pop_front(1);
    CircularBuffer(cb_beta).pop_front(1);
    CircularBuffer(cb_qk).pop_front(1);

    // decay_q = exp(g) * rq
    CircularBuffer(cb_decay).wait_front(1);
    CircularBuffer(cb_decay_q).reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_decay);
    copy_tile(cb_decay, 0, 0);
    copy_tile(cb_inv_norm, 0, 1);  // rq
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_decay_q);
    tile_regs_release();
    CircularBuffer(cb_decay_q).push_back(1);
    CircularBuffer(cb_inv_norm).pop_front(3);
}

// The group of unit u inside this core's units [u, end): the units of the same (b, j) = u / Vt -> one past its last
// (the reader's and writer's split).
template <uint32_t Vt>
inline uint32_t unit_group_end(uint32_t u, uint32_t end) {
    const uint32_t head_end = (u / Vt + 1) * Vt;
    return head_end < end ? head_end : end;
}

void kernel_main() {
    constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
    constexpr uint32_t Vt = get_named_compile_time_arg_val("Vt");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t scale_bits = get_named_compile_time_arg_val("scale");  // q scale, fp32 bits
    constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps");      // l2 norm epsilon, fp32 bits
    const uint32_t start_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    const uint32_t end_unit = start_unit + num_units;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_h, cb_kh);

    for (uint32_t u = start_unit; u < end_unit;) {
        const uint32_t group_end = unit_group_end<Vt>(u, end_unit);
        const uint32_t G = group_end - u;
        for (uint32_t t = 0; t < tokens; t++) {
            // Token 0 reads the states from the reader, token t >= 1 the ones token t - 1 left in cb_hn, unit order.
            const uint32_t state = t == 0 ? cb_h : cb_hn;
            const uint32_t state32 = t == 0 ? cb_h32 : cb_hn32;
            const bool next_token_reads_it = t + 1 < tokens;

            token_scalars(Kt, scale_bits, eps_bits);  // once for the G units of the group

            for (uint32_t g = 0; g < G; g++) {
                // kh = k @ h, qh = q @ h of the raw q and k; the norms come in through decay_k and decay_q
                CircularBuffer(state).wait_front(Kt);
                matmul_row(cb_k, state, cb_kh, Kt);
                matmul_row(cb_q, state, cb_qh, Kt);
                CircularBuffer(state).pop_front(Kt);

                // delta = v - decay_k * kh;  o = decay_q * qh + bqk * delta;  bdelta = beta_f * delta
                CircularBuffer(cb_v).wait_front(1);
                CircularBuffer(cb_kh).wait_front(1);
                CircularBuffer(cb_qh).wait_front(1);
                CircularBuffer(cb_decay_k).wait_front(1);
                CircularBuffer(cb_decay_q).wait_front(1);
                CircularBuffer(cb_beta_f).wait_front(1);
                CircularBuffer(cb_bqk).wait_front(1);
                CircularBuffer(cb_o).reserve_back(1);
                CircularBuffer(cb_bdelta).reserve_back(1);
                tile_regs_acquire();
                copy_init(cb_v);
                copy_tile(cb_v, 0, 0);
                copy_tile(cb_kh, 0, 1);
                copy_tile(cb_decay_k, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);  // dst0 = delta
                copy_init(cb_qh);
                copy_tile(cb_qh, 0, 1);
                copy_tile(cb_decay_q, 0, 2);
                copy_tile(cb_bqk, 0, 3);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);  // dst1 = decay_q * qh
                mul_binary_tile(3, 0, 3);  // dst3 = bqk * delta
                add_binary_tile_init();
                add_binary_tile(1, 3, 1);  // dst1 = o
                copy_init(cb_beta_f);
                copy_tile(cb_beta_f, 0, 3);
                mul_binary_tile_init();
                mul_binary_tile(0, 3, 0);  // dst0 = bdelta
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(1, cb_o);
                pack_tile(0, cb_bdelta);
                tile_regs_release();
                CircularBuffer(cb_o).push_back(1);
                CircularBuffer(cb_bdelta).push_back(1);
                CircularBuffer(cb_v).pop_front(1);
                CircularBuffer(cb_kh).pop_front(1);
                CircularBuffer(cb_qh).pop_front(1);

                // h[kt] = decay * h[kt] + kc[kt] @ bdelta  (the matmul is the outer product k^T (beta * delta)); the
                // new tile goes to the writer (slot t) and, unless this is the last token, to cb_hn for token t + 1.
                // cb_hn holds G + 1 states: this unit's old one (still read), the group's others, and its new one.
                CircularBuffer(cb_bdelta).wait_front(1);
                CircularBuffer(state32).wait_front(Kt);
                CircularBuffer(cb_h_out).reserve_back(Kt);
                if (next_token_reads_it) {
                    CircularBuffer(cb_hn).reserve_back(Kt);
                    CircularBuffer(cb_hn32).reserve_back(Kt);
                }
                for (uint32_t kt = 0; kt < Kt; kt++) {
                    tile_regs_acquire();
                    matmul_reconfig_and_init(cb_kc, cb_bdelta);
                    matmul_tiles(cb_kc, cb_bdelta, kt, 0, 0);
                    copy_init(state32);
                    copy_tile(state32, kt, 1);
                    copy_tile(cb_decay, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_h_out, kt);
                    if (next_token_reads_it) {
                        pack_tile(0, cb_hn, kt);
                    }
                    tile_regs_release();
                }
                CircularBuffer(cb_h_out).push_back(Kt);
                if (next_token_reads_it) {
                    CircularBuffer(cb_hn).push_back(Kt);
                    CircularBuffer(cb_hn32).push_back(Kt);
                }
                CircularBuffer(state32).pop_front(Kt);
                CircularBuffer(cb_bdelta).pop_front(1);
            }

            // The token's q, k, kc and scalars, after every unit of the group used them
            CircularBuffer(cb_q).pop_front(Kt);
            CircularBuffer(cb_k).pop_front(Kt);
            CircularBuffer(cb_kc).pop_front(Kt);
            CircularBuffer(cb_decay).pop_front(1);
            CircularBuffer(cb_decay_k).pop_front(1);
            CircularBuffer(cb_decay_q).pop_front(1);
            CircularBuffer(cb_beta_f).pop_front(1);
            CircularBuffer(cb_bqk).pop_front(1);
        }
        u = group_end;
    }
}
