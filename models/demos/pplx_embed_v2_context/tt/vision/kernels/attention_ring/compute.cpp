// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of attention_ring, for the rows of one core and one head:
//   1. [q k v] = x Wqkv + b
//   2. the rotary, as in global_attention/ring_compute.cpp
//   3. the attention over the own key / value chunk and those that come around the ring (global_attention/phases.h)
//   4. y = [outputs of all heads] Wproj + b, two tile columns of it
// A bias is one more inner step of its matmul: a tile with ones in columns 0 to 2 times a weight tile whose first rows sum
// up to the bias. LoFi matmuls, 16-bit DEST.
// Compile-time args: St, M (cores per head), Kc = max rows, H, Kt, first page of the qkv weight, spare pages of the weight buffer, MathExp,
// Spare (1 if spare cores work on the last rows of the larger groups)
// ROW_MAX (define): scores of any size, see row_max.h.
// Runtime args: position in the ring

#include "api/compute/eltwise_binary.h"
#include "../global_attention/phases.h"
#include "../zigzag.h"
#include "layout.h"
#ifdef ROW_MAX
#include "row_max.h"
#endif

using namespace layout;

constexpr uint32_t k_cb = 1, v_cb = 2, x_cb = 8, r_cb = 9;

ALWI void token(uint32_t cb) {
    cb_reserve_back(cb, 1);
    cb_push_back(cb, 1);
}

// The projection to q, k, v goes in parts, a row times some rows of the weight. The parts of a row are the same in every run, whatever arrives
// first: other partial sums round in another way, which the accuracy of the embeddings shows. The first SLOTS rows, which are here while the
// weight comes in, take it share by share from the core's own one on, around; the others KSTEP rows of it at a time.
constexpr uint32_t KSTEP = 6;
struct Part {
    uint32_t e, i;  // row of the order, part
    uint32_t pack() const { return e | i << 8; }
    static Part unpack(uint32_t v) { return {v & 0xFF, v >> 8}; }
};

#ifdef TRISC_UNPACK
inline uint32_t tiles_here(uint32_t cb) {
    return (uint16_t)(reg_read((uint32_t)get_cb_tiles_received_ptr(cb)) - get_local_cb_interface(cb).tiles_acked);
}

// Waits until there is a part to do: of the first such row.
inline Part next_part(const uint8_t* done, uint32_t finished, uint32_t rows, uint32_t M) {
    ZONE("X W WAIT");
    while (true) {
        const uint32_t shares = tiles_here(tok_wq), here = finished + tiles_here(tok_x);
        for (uint32_t e = finished; e < rows && e < here; ++e) {
            if (e < SLOTS ? done[e] < shares : shares == M) {
                return {e, done[e]};
            }
        }
    }
}
#endif

// acc -> the output of this head in its place of the region, for all cores of the group
ALWI void normalize_into(uint32_t cb, uint32_t first, uint32_t rows, uint32_t max_rows) {
    ZONE("NORM");
    CircularBuffer cb_acc(acc_cb);
    cb_acc.push_back(3 * max_rows);
    cb_acc.wait_front(3 * max_rows);
    reconfig_data_format_srca(acc_cb);
    pack_reconfig_data_format(cb);
    pack_width(cb, 1);
    copy_init(acc_cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal, DST_ACCUM_MODE>()));
    for (uint32_t r = 0; r < rows; r += 2) {
        const uint32_t n = r + 1 < rows ? 2 : 1;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_sums(r + i, rows, 3 * i);
        }
        for (uint32_t j = 0; j < n; ++j) {
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, divide_pair, (0), 3 * j, VectorMode::None)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(3 * j, cb, first + 2 * (r + j));
            pack_tile<true>(3 * j + 1, cb, first + 2 * (r + j) + 1);
        }
        tile_regs_release();
    }
    cb_acc.pop_front(3 * max_rows);
}

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t Kc = get_compile_time_arg_val(2);
    constexpr uint32_t H = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t WQ0 = get_compile_time_arg_val(5);
    constexpr uint32_t Pad = get_compile_time_arg_val(6);
    constexpr uint32_t MathExp = get_compile_time_arg_val(7);
    constexpr bool Spare = get_compile_time_arg_val(8) != 0;
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t head = get_arg_val<uint32_t>(1);
    auto rows_of = [](uint32_t m) { return St / M + (m >= M - St % M ? 1 : 0); };
    const uint32_t rows = rows_of(me);
    const uint32_t att_rows = Spare ? St / M : rows;  // rows whose attention is computed here
    enum { COS, SIN, NEG_SIN, ONE };
    static_assert(Kt % KSTEP == 0);
    CircularBuffer cb_q(q_cb), cb_k(k_cb), cb_v(v_cb), cb_acc(acc_cb), cb_xr(x_cb), cb_r(r_cb);
    CircularBuffer cb_tx(tok_x), cb_y(out_cb);

    compute_kernel_hw_startup(cb_wq, cb_x, x_cb);
#ifdef ROW_MAX
    PACK((ckernel::sfpu::exp_bits_init<true>()));
#else
    PACK((ckernel::sfpu::exp_bits_init()));  // long before the math thread uses it
    MATH((ckernel::sfpu::exp_bits_math_init()));
#endif
    {
        ZONE("QKV");
        CircularBuffer cb_tw(tok_wq);
        cb_xr.reserve_back(QKV * Kc);
        reconfig_data_format(cb_wq, cb_x);
        pack_reconfig_data_format(x_cb);
        pack_width(x_cb, QKV);
        lofi_init(cb_x, cb_wq, false, QKV, 1, Kt);
        uint32_t row_of[Kc];  // the order of the rows: see the reader
        for (uint32_t s = 0, e = 0; s < H; ++s) {
            const uint32_t p = (head + H - s) % H, first = Piece::first(rows, H, p), n = Piece::rows(rows, H, p);
            for (uint32_t i = 0; i < n; ++i) {
                row_of[e++] = first + i;
            }
        }
        // While the shares come in, there are new rows for the shares so far and old rows for the new shares; then the rows are finished one by
        // one, so their slots are free for further ones early. The unpack thread decides and tells the others.
        // The packer adds up the partial sums: one long sum in 16-bit DEST loses accuracy.
        uint8_t done[Kc] = {};  // parts
        for (uint32_t finished = 0; finished < rows;) {
            Part part{};
            UNPACK((part = next_part(done, finished, rows, M)));
            UNPACK((mailbox_write(ThreadId::MathThreadId, part.pack())));
            UNPACK((mailbox_write(ThreadId::PackThreadId, part.pack())));
            MATH((part = Part::unpack(mailbox_read(ThreadId::UnpackThreadId))));
            PACK((part = Part::unpack(mailbox_read(ThreadId::UnpackThreadId))));
            const uint32_t x0 = (part.e % SLOTS) * Kt, s = (me + part.i) % M;
            const bool early = part.e < SLOTS, last = part.i + 1 == (early ? M : Kt / KSTEP);
            const uint32_t k0 = early ? share(s, Kt, M) : part.i * KSTEP, to = early ? share(s + 1, Kt, M) : k0 + KSTEP;
            const uint32_t k1 = to < Kt ? to : Kt;
            tile_regs_acquire();
            for (uint32_t k = k0; k < k1; ++k) {
                lofi_block(cb_x, cb_wq, x0 + k, WQ0 + k * QKV, false, QKV, 1, Kt);
            }
            if (last) {  // the bias: its ones tile is written while the shares come in
                lofi_block(cb_ones_x, cb_wq, 0, WQ0 + Kt * QKV, false, QKV, 1, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(part.i > 0);
            pack_run(0, x_cb, row_of[part.e] * QKV);
            tile_regs_release();
            done[part.e] = part.i + 1;
            if (last) {  // the rows finish in their order
                cb_tx.pop_front(1);
                ++finished;
            }
        }
        pack_reconfig_l1_acc(0);
        cb_xr.push_back(QKV * Kc);
    }
    {
        ZONE("ROPE");
        cb_q.reserve_back(2 * Kc);
        cb_xr.wait_front(QKV * Kc);
        reconfig_data_format(x_cb, r_cb);
        pack_reconfig_data_format(q_cb);
        pack_width(q_cb, 1);
        mul_init(x_cb, r_cb);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t x = r * QKV;
            cb_r.wait_front(4);
            tile_regs_acquire();
            for (uint32_t s = 0; s < 4; s += 2) {
                mul_tiles(x_cb, r_cb, x + s, COS, s);
                mul_tiles(x_cb, r_cb, x + s + 1, NEG_SIN, s);
                mul_tiles(x_cb, r_cb, x + s + 1, COS, s + 1);
                mul_tiles(x_cb, r_cb, x + s, SIN, s + 1);
            }
            mul_tiles(x_cb, r_cb, x + 4, ONE, 4);
            mul_tiles(x_cb, r_cb, x + 5, ONE, 5);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, q_cb, 2 * r);
            pack_tile<true>(1, q_cb, 2 * r + 1);
            pack_tile<true>(2, k_cb, r);
            pack_tile<true>(3, k_cb, Kc + r);
            pack_tile<true>(4, v_cb, 3 * r);
            pack_tile<true>(5, v_cb, 3 * r + 1);
            tile_regs_release();
            cb_r.pop_front(4);
        }
        cb_xr.pop_front(QKV * Kc);
        cb_q.push_back(2 * Kc);
        if constexpr (Spare) {
            token(tok_keep);
        }
        token(tok_kv);  // the reader pushes the chunk: it owns the write side of these buffers
    }
    cb_q.wait_front(2 * Kc);
    cb_xr.reserve_back(QKV * Kc);  // the unpacker is done with the memory of acc
    cb_acc.reserve_back(3 * Kc);
    for (uint32_t t = 0; t < M; ++t) {  // the own chunk first
        const uint32_t keys = rows_of(me >= t ? me - t : me + M - t);
        cb_k.wait_front(2 * Kc);
#ifdef ROW_MAX
        raw_scores(k_cb, att_rows, Kc, keys, Kc, Pad);
        if (keys == Kc) {
            row_max<Kc>(att_rows, Kc, Kc, t == 0);
        } else {
            row_max<Kc - 1>(att_rows, Kc, Kc, t == 0);  // the chunks differ by one row at most
        }
        exp_weights(att_rows, Kc, keys, Kc, Pad);
        if (t > 0) {
            rescale(att_rows, Kc);
        }
#else
        scores<MathExp>(k_cb, att_rows, Kc, keys, Kc, Pad);
#endif
        cb_k.pop_front(2 * Kc);
        cb_v.wait_front(3 * Kc);
        values(v_cb, att_rows, Kc, keys, Kc, t == 0, Pad);
        cb_v.pop_front(3 * Kc);
    }
    CircularBuffer(w_cb).reserve_back(Kc * Kc + Pad);  // the unpacker is done with the last weights
    token(tok_free);
    normalize_into(cb_g, head * 2 * Kc, att_rows, Kc);
    token(tok_own);
    {
        ZONE("PROJ");
        // The heads as they arrive (own, previous core's, ...), BATCH at a time; the packer adds the partial sums up.
        constexpr uint32_t BATCH = 3, chunks = (Kc + 3) / 4;
        CircularBuffer cb_all(tok_all);
        CircularBuffer(cb_wp).wait_front((Kt + 1) * 2);
        reconfig_data_format(cb_wp, cb_g);
        pack_reconfig_data_format(out_cb);
        pack_width(out_cb, 1);
        cb_y.reserve_back(8 * chunks);
        zigzag_begin<false>(cb_g, cb_wp);
        for (uint32_t a = 0; a < H; a += BATCH) {
            const uint32_t heads = H - a < BATCH ? H - a : BATCH;
            const bool last = a + heads == H;
            cb_all.wait_front(a + heads);
            pack_reconfig_l1_acc(a > 0);
            for (uint32_t r = 0; r < rows; r += 4) {
                const uint32_t n = rows - r < 4 ? rows - r : 4;
                tile_regs_acquire();
                for (uint32_t i = 0; i < heads; ++i) {
                    const uint32_t j = (head + H - a - i) % H;
                    zigzag_columns(cb_g, cb_wp, j * 2 * Kc + 2 * r, 2, 4 * j, 2, n, 2);
                }
                if (last) {
                    zigzag_columns(cb_ones8, cb_wp, 0, 1, 2 * Kt, 2, n, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 2 * n; ++j) {
                    pack_tile<true>(j, out_cb, j - j % 2 + zigzag_pair(j) + (last ? 0 : 2 * r));
                }
                tile_regs_release();
                if (last) {
                    cb_y.push_back(8);  // moves the start of the buffer: hence the other index above
                    token(tok_y);
                }
            }
        }
        zigzag_end();
        pack_reconfig_l1_acc(0);
        cb_all.pop_front(H);
    }
}
