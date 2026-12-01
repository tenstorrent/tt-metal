// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for gdn_decode. One work unit is (user b, head j, V-column tile vt).
//
// q, k, v keep the heads in tile rows ([B,1,H,*]), so the reader copies only row j of each tile into
// row 0 of a CB tile; the rest of those CB tiles is zeroed once at the start and never written again.
// k also goes to cb_kc as a column (column 0), the shape the outer product and q . k need.
// g and beta land in element [0,0] of their CB tile; compute broadcasts them.
//
// fused_qkv (gdn_decode_qkv): q, k and v are all the conv output qkv [1, B, C] bf16, user b in row b of its one tile
// row. Value head j takes q and k from key head j / rf (tile columns (j / rf) * Kt and k_col0 + (j / rf) * Kt) and
// v from tile column v_col0 + j * Vt + vt; row b of those bf16 tiles goes to row 0 of the fp32 CB tiles (exact: a
// bf16 is the high half of its fp32), so compute sees the same tiles as from q, k, v.
//
// raw_gates (gdn_decode_qkv with dt_bias and neg_exp_A): g and beta are the raw projections a and b [1, B, H] bf16,
// user b in row b. The reader puts a, dt_bias, neg_exp_A and b of the head at [0,0] of the four cb_gates tiles (fp32);
// compute makes g and beta from them.
//
// Runtime args:
//   0  q_addr   1  k_addr   2  v_addr   3  g_addr   4  beta_addr   5  h_addr
//   6  start_unit   7  num_units   8  dt_bias_addr   9  neg_exp_A_addr (with raw_gates)
//
// Compile-time args: H, Ht, Kt, Vt, fused_qkv, rf, k_col0, v_col0, raw_gates, then TensorAccessorArgs for q, k, v, g,
// beta, h (and dt_bias, neg_exp_A, with raw_gates).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_q = tt::CBIndex::c_0;
constexpr uint32_t cb_k = tt::CBIndex::c_1;
constexpr uint32_t cb_kc = tt::CBIndex::c_2;
constexpr uint32_t cb_v = tt::CBIndex::c_3;
constexpr uint32_t cb_g = tt::CBIndex::c_4;
constexpr uint32_t cb_beta = tt::CBIndex::c_5;
constexpr uint32_t cb_h = tt::CBIndex::c_6;
constexpr uint32_t cb_h32 = tt::CBIndex::c_7;  // same L1 as cb_h
constexpr uint32_t cb_qc = tt::CBIndex::c_8;   // q as a column, for q . q
constexpr uint32_t cb_qkv_tiles = tt::CBIndex::c_9;  // fused_qkv: bf16 qkv tiles, before their row goes to fp32
constexpr uint32_t cb_gates = tt::CBIndex::c_10;     // raw_gates: a, dt_bias, neg_exp_A, b at [0,0]

// bf16 tile of qkv (fused_qkv): four 16x16 faces of 512 bytes, a face row is 32 bytes.
constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t BF16_FACE_BYTES = 512;
constexpr uint32_t BF16_FACE_ROW_BYTES = 32;

// The bf16 reads take the 64-byte aligned block that holds the bytes needed, not the whole 2 KiB tile.
constexpr uint32_t ALIGNED_READ_BYTES = 64;

// fp32 tile: four 16x16 faces of 1 KiB, a face row is 64 bytes.
constexpr uint32_t FACE_BYTES = 1024;
constexpr uint32_t FACE_ROW_BYTES = 64;

// Byte offset of row r (0..31) inside the left face pair of a tile; the right half of the row is FACE_BYTES later.
inline uint32_t row_offset(uint32_t r) { return (r / 16) * 2 * FACE_BYTES + (r % 16) * FACE_ROW_BYTES; }

// Copies row `row` of `num_tiles` source tiles into row 0 of consecutive CB tiles.
template <typename Accessor>
inline void read_rows(
    const Noc& noc,
    const Accessor& src,
    const CircularBuffer& cb,
    uint32_t first_page,
    uint32_t num_tiles,
    uint32_t row,
    uint32_t tile_bytes) {
    const uint32_t off = row_offset(row);
    for (uint32_t t = 0; t < num_tiles; t++) {
        noc.async_read(src, cb, FACE_ROW_BYTES, {.page_id = first_page + t, .offset_bytes = off}, {.offset_bytes = t * tile_bytes});
        noc.async_read(
            src,
            cb,
            FACE_ROW_BYTES,
            {.page_id = first_page + t, .offset_bytes = off + FACE_BYTES},
            {.offset_bytes = t * tile_bytes + FACE_BYTES});
    }
}

// fused_qkv: row `row` of `num_tiles` bf16 qkv tiles (pages first_page ..) into row 0 of consecutive fp32 CB tiles.
// The row is a 32-byte face row in each of the tile's two face columns. Each is read as the 64-byte aligned block that
// holds it (two reads of 64 bytes per tile, not the 2 KiB tile) into cb_qkv_tiles, then widened to fp32.
template <typename Accessor>
inline void read_rows_bf16(
    const Noc& noc,
    const Accessor& src,
    const CircularBuffer& cb,
    uint32_t first_page,
    uint32_t num_tiles,
    uint32_t row,
    uint32_t tile_bytes) {
    CircularBuffer qkv_cb(cb_qkv_tiles);
    const uint32_t src_row = (row / 16) * 2 * BF16_FACE_BYTES + (row % 16) * BF16_FACE_ROW_BYTES;
    const uint32_t block = src_row & ~(ALIGNED_READ_BYTES - 1);  // the aligned block that holds the face row
    const uint32_t in_block = src_row - block;                   // 0 or 32
    for (uint32_t t = 0; t < num_tiles; t++) {
        for (uint32_t half = 0; half < 2; half++) {
            noc.async_read(
                src,
                qkv_cb,
                ALIGNED_READ_BYTES,
                {.page_id = first_page + t, .offset_bytes = block + half * BF16_FACE_BYTES},
                {.offset_bytes = (2 * t + half) * ALIGNED_READ_BYTES});
        }
    }
    noc.async_read_barrier();
    for (uint32_t t = 0; t < num_tiles; t++) {
        for (uint32_t half = 0; half < 2; half++) {
            auto* s = reinterpret_cast<volatile uint16_t*>(
                qkv_cb.get_write_ptr() + (2 * t + half) * ALIGNED_READ_BYTES + in_block);
            auto* d = reinterpret_cast<volatile uint32_t*>(cb.get_write_ptr() + t * tile_bytes + half * FACE_BYTES);
            for (uint32_t c = 0; c < 16; c++) {
                d[c] = static_cast<uint32_t>(s[c]) << 16;
            }
        }
    }
}

// Writes the row-0 vector of Kt row tiles as column 0 of Kt column tiles: element [0, c] goes to [c, 0].
template <uint32_t Kt, uint32_t tile_bytes>
inline void row_to_column(const CircularBuffer& row_cb, const CircularBuffer& col_cb) {
    constexpr uint32_t tile_words = tile_bytes / sizeof(uint32_t);
    auto* row = reinterpret_cast<volatile uint32_t*>(row_cb.get_write_ptr());
    auto* col = reinterpret_cast<volatile uint32_t*>(col_cb.get_write_ptr());
    for (uint32_t kt = 0; kt < Kt; kt++) {
        for (uint32_t c = 0; c < 32; c++) {
            col[kt * tile_words + (c / 16) * 512 + (c % 16) * 16] = row[kt * tile_words + (c / 16) * 256 + c % 16];
        }
    }
}

// Puts element [0, col] of a [*, 1, H] tile into element [0, 0] of the CB tile at byte offset dst (default the first).
template <typename Accessor>
inline void read_scalar(
    const Noc& noc, const Accessor& src, const CircularBuffer& cb, uint32_t page, uint32_t col, uint32_t dst = 0) {
    noc.async_read(
        src, cb, FACE_ROW_BYTES, {.page_id = page, .offset_bytes = (col / 16) * FACE_BYTES}, {.offset_bytes = dst});
    noc.async_read_barrier();
    auto* p = reinterpret_cast<volatile uint32_t*>(cb.get_write_ptr() + dst);
    p[0] = p[col % 16];
}

// raw_gates: element [row, col] of a bf16 [1, B, H] tile (page) as fp32 at [0, 0] of the CB tile at byte offset dst.
// Only the 64-byte aligned block that holds the element is read, into cb_qkv_tiles, as read_rows_bf16 does.
template <typename Accessor>
inline void read_scalar_bf16(
    const Noc& noc,
    const Accessor& src,
    const CircularBuffer& cb,
    uint32_t page,
    uint32_t row,
    uint32_t col,
    uint32_t dst) {
    CircularBuffer qkv_cb(cb_qkv_tiles);
    const uint32_t offset = (((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16) * sizeof(uint16_t);
    const uint32_t block = offset & ~(ALIGNED_READ_BYTES - 1);
    noc.async_read(src, qkv_cb, ALIGNED_READ_BYTES, {.page_id = page, .offset_bytes = block}, {.offset_bytes = 0});
    noc.async_read_barrier();
    auto* s = reinterpret_cast<volatile uint16_t*>(qkv_cb.get_write_ptr() + offset - block);
    auto* d = reinterpret_cast<volatile uint32_t*>(cb.get_write_ptr() + dst);
    d[0] = static_cast<uint32_t>(s[0]) << 16;
}

// raw_gates: a, dt_bias, neg_exp_A and b of user b, head j into tiles 0 .. 3 of cb_gates. A template, so that without
// raw_gates the dt_bias and neg_exp_A accessor args (which then do not exist) are never read.
template <bool raw_gates, uint32_t gate_args_offset, typename AccessorA, typename AccessorB>
inline void read_raw_gates(
    const Noc& noc, const AccessorA& a, const AccessorB& b_proj, uint32_t b, uint32_t j, uint32_t tile_bytes) {
    if constexpr (raw_gates) {
        constexpr auto dt_bias_args = TensorAccessorArgs<gate_args_offset>();
        constexpr auto neg_exp_a_args = TensorAccessorArgs<dt_bias_args.next_compile_time_args_offset()>();
        const auto dt_bias = TensorAccessor(dt_bias_args, get_arg_val<uint32_t>(8), tile_bytes);
        const auto neg_exp_a = TensorAccessor(neg_exp_a_args, get_arg_val<uint32_t>(9), tile_bytes);
        CircularBuffer gates_cb(cb_gates);
        gates_cb.reserve_back(4);
        read_scalar_bf16(noc, a, gates_cb, j / 32, b, j % 32, 0);
        read_scalar(noc, dt_bias, gates_cb, j / 32, j % 32, tile_bytes);
        read_scalar(noc, neg_exp_a, gates_cb, j / 32, j % 32, 2 * tile_bytes);
        read_scalar_bf16(noc, b_proj, gates_cb, j / 32, b, j % 32, 3 * tile_bytes);
        gates_cb.push_back(4);
    }
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t Vt = get_compile_time_arg_val(3);
    constexpr bool fused_qkv = get_compile_time_arg_val(4) == 1;
    constexpr uint32_t rf = get_compile_time_arg_val(5);      // value heads per key head (fused_qkv)
    constexpr uint32_t k_col0 = get_compile_time_arg_val(6);  // first k tile column of qkv (fused_qkv)
    constexpr uint32_t v_col0 = get_compile_time_arg_val(7);  // first v tile column of qkv (fused_qkv)
    constexpr bool raw_gates = get_compile_time_arg_val(8) == 1;  // g and beta are the raw a and b, bf16

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);
    const uint32_t beta_addr = get_arg_val<uint32_t>(4);
    const uint32_t h_addr = get_arg_val<uint32_t>(5);
    const uint32_t start_unit = get_arg_val<uint32_t>(6);
    const uint32_t num_units = get_arg_val<uint32_t>(7);

    constexpr uint32_t tile_bytes = get_tile_size(cb_h);

    // q, k, v pages: fp32 tiles, or the bf16 qkv tiles with fused_qkv
    constexpr uint32_t qkv_tile_bytes = fused_qkv ? BF16_TILE_BYTES : tile_bytes;

    constexpr auto q_args = TensorAccessorArgs<9>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_args, q_addr, qkv_tile_bytes);
    const auto k = TensorAccessor(k_args, k_addr, qkv_tile_bytes);
    const auto v = TensorAccessor(v_args, v_addr, qkv_tile_bytes);
    constexpr uint32_t gate_tile_bytes = raw_gates ? BF16_TILE_BYTES : tile_bytes;
    const auto g = TensorAccessor(g_args, g_addr, gate_tile_bytes);
    const auto beta = TensorAccessor(beta_args, beta_addr, gate_tile_bytes);
    const auto h = TensorAccessor(h_args, h_addr, tile_bytes);

    Noc noc;
    CircularBuffer q_cb(cb_q), k_cb(cb_k), kc_cb(cb_kc), v_cb(cb_v);
    CircularBuffer g_cb(cb_g), beta_cb(cb_beta), h_cb(cb_h), h32_cb(cb_h32), qc_cb(cb_qc);

    // Zero every page of the row and column CBs once; later writes only touch row 0 or column 0.
    constexpr uint32_t num_buffers = 2;
    q_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(q_cb, num_buffers * Kt * tile_bytes);
    k_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(k_cb, num_buffers * Kt * tile_bytes);
    kc_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(kc_cb, num_buffers * Kt * tile_bytes);
    qc_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(qc_cb, num_buffers * Kt * tile_bytes);
    v_cb.reserve_back(num_buffers);
    noc.async_write_zeros(v_cb, num_buffers * tile_bytes);
    noc.write_zeros_l1_barrier();

    for (uint32_t u = start_unit; u < start_unit + num_units; u++) {
        const uint32_t b = u / (H * Vt);
        const uint32_t j = (u / Vt) % H;
        const uint32_t vt = u % Vt;
        const uint32_t head_tile = b * Ht + j / 32;  // tile row of [B,1,H,*] that holds head j
        const uint32_t row = j % 32;
        // q, k, their columns, g and beta belong to the head: read once, at the head's first unit on this core
        // (vt 0, or wherever the core's range starts); compute keeps them for the head's other units.
        const bool head_start = u == start_unit || vt == 0;

        // State h[b, j, :, vt]: Kt tiles, one per K-row tile. cb_h32 is the same memory, so push it too.
        h_cb.reserve_back(Kt);
        h32_cb.reserve_back(Kt);
        for (uint32_t kt = 0; kt < Kt; kt++) {
            noc.async_read(h, h_cb, tile_bytes, {.page_id = ((b * H + j) * Kt + kt) * Vt + vt}, {.offset_bytes = kt * tile_bytes});
        }

        if constexpr (fused_qkv) {
            // Row b of qkv; value head j's q and k come from key head j / rf.
            const uint32_t key_head = j / rf;
            if (head_start) {
                q_cb.reserve_back(Kt);
                read_rows_bf16(noc, q, q_cb, key_head * Kt, Kt, b, tile_bytes);
                k_cb.reserve_back(Kt);
                read_rows_bf16(noc, k, k_cb, k_col0 + key_head * Kt, Kt, b, tile_bytes);
            }
            v_cb.reserve_back(1);
            read_rows_bf16(noc, v, v_cb, v_col0 + j * Vt + vt, 1, b, tile_bytes);
        } else {
            if (head_start) {
                q_cb.reserve_back(Kt);
                read_rows(noc, q, q_cb, head_tile * Kt, Kt, row, tile_bytes);
                k_cb.reserve_back(Kt);
                read_rows(noc, k, k_cb, head_tile * Kt, Kt, row, tile_bytes);
            }
            v_cb.reserve_back(1);
            read_rows(noc, v, v_cb, head_tile * Vt + vt, 1, row, tile_bytes);
        }
        noc.async_read_barrier();

        if (head_start) {
            // k as a column, for the outer product, q . k and k . k.
            kc_cb.reserve_back(Kt);
            row_to_column<Kt, tile_bytes>(k_cb, kc_cb);
            // q as a column, for q . q.
            qc_cb.reserve_back(Kt);
            row_to_column<Kt, tile_bytes>(q_cb, qc_cb);

            if constexpr (raw_gates) {
                read_raw_gates<raw_gates, h_args.next_compile_time_args_offset()>(noc, g, beta, b, j, tile_bytes);
            } else {
                g_cb.reserve_back(1);
                read_scalar(noc, g, g_cb, head_tile, row);
                beta_cb.reserve_back(1);
                read_scalar(noc, beta, beta_cb, head_tile, row);
            }
        }

        h_cb.push_back(Kt);
        h32_cb.push_back(Kt);
        if (head_start) {
            q_cb.push_back(Kt);
            k_cb.push_back(Kt);
            kc_cb.push_back(Kt);
            qc_cb.push_back(Kt);
            if constexpr (!raw_gates) {
                g_cb.push_back(1);
                beta_cb.push_back(1);
            }
        }
        v_cb.push_back(1);
    }
}
