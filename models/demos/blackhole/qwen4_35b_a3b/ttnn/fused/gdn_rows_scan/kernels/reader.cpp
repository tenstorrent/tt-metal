// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 TP4 slot-major scan reader. One item is (value head h, user u), with a whole 128-wide head per core. Projection
// row j*B+u is user u's row j. For convolution slot i, destination row j*B+u comes from projection row (j-3+i)*B+u,
// or from history role i+j when j+i<3. Thus no other user's rows enter a lane's shifted window. The unchanged scan
// compute receives whole tiles; masks, gates and the writer select the same j*B+u rows.
//
// The raw q/k/v projection bytes are also written to W1..WR before the compute consumes cb_p. Every value-head item
// writes its v tiles; the even head of each GQA2 pair writes the shared q/k tiles. Valid role rows are byte copies;
// rows B..31 are zeroed from cb_zero. State page t of (h,u) is (h*B+u)*16+t, the P3 head-major layout.
//
// Compile-time args: 0 R, 1 block_tiles (=4), 2 B; then TensorAccessorArgs of projected, A/B/C, tap0..3, dtna, norm,
// state and eight write roles (R=4 repeats W1 in unused slots). Runtime args: the same tensor addresses, then items,
// then (head, lane) pairs. Snapshot and final-state writes are exclusively in writer.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/row_mask.h"

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_gall = 13, cb_beta = 18, cb_decay = 19, cb_zero = 28;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t lanes = get_compile_time_arg_val(2);
constexpr uint32_t value_heads = 8, qk_heads = 4, head_tiles = 4, qk_tiles = 2 * head_tiles;
constexpr uint32_t conv_tiles = qk_tiles + block_tiles, block_state_tiles = head_tiles * block_tiles;
constexpr uint32_t k_tile0 = 16, v_tile0 = 32, z_tile0 = 64, a_tile = 96, b_tile = 97;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;
constexpr uint32_t face_bytes = fused_rows::face_bytes, half_row_bytes = fused_rows::half_row_bytes;
constexpr uint32_t history_rows = 3, max_rows = 8;
static_assert(block_tiles == head_tiles, "one whole value head per item");
static_assert((lanes == 4 && rows == 8) || (lanes == 8 && rows == 4), "TP4 B4/R8 or B8/R4 only");
static_assert(lanes * rows == 32, "the prototype projection fills one tile");

template <typename Accessor>
void read_pages(uint32_t cb_id, const Accessor& tensor, const uint32_t* page_ids, uint32_t count, uint32_t page_bytes) {
    const Noc noc;
    CircularBuffer cb(cb_id);
    cb.reserve_back(count);
    for (uint32_t t = 0; t < count; ++t) {
        noc.async_read(
            tensor, cb, tensor.get_aligned_page_size(), {.page_id = page_ids[t]}, {.offset_bytes = t * page_bytes});
    }
}

inline void fill_tile_words(uint32_t l1_addr, uint32_t value) {
    CoreLocalMem<volatile uint32_t> words(l1_addr);
    for (uint32_t k = 0; k < fp32_tile_bytes / 4; k += 8) {
        words[k] = value;
        words[k + 1] = value;
        words[k + 2] = value;
        words[k + 3] = value;
        words[k + 4] = value;
        words[k + 5] = value;
        words[k + 6] = value;
        words[k + 7] = value;
    }
}

struct ConvInputs {
    uint32_t projected;
    uint32_t slots;
    uint32_t taps;
};

// Copy one contiguous B-row half-row group of a selected history role. role = 0/1/2 selects A/B/C.
template <typename H0, typename H1, typename H2>
void read_history_half(
    uint32_t role,
    uint32_t page,
    uint32_t source_offset,
    uint32_t destination,
    uint32_t destination_offset,
    const H0& h0,
    const H1& h1,
    const H2& h2) {
    const Noc noc;
    const CoreLocalMem<uint32_t> dst(destination);
    if (role == 0) {
        noc.async_read(
            h0,
            dst,
            lanes * half_row_bytes,
            {.page_id = page, .offset_bytes = source_offset},
            {.offset_bytes = destination_offset});
    } else if (role == 1) {
        noc.async_read(
            h1,
            dst,
            lanes * half_row_bytes,
            {.page_id = page, .offset_bytes = source_offset},
            {.offset_bytes = destination_offset});
    } else {
        noc.async_read(
            h2,
            dst,
            lanes * half_row_bytes,
            {.page_id = page, .offset_bytes = source_offset},
            {.offset_bytes = destination_offset});
    }
}

// Assemble all three shifted slots directly in slot-major order. k=1..3 is the delay. Rows d>=k*B take projection
// row d-k*B; rows j*B..j*B+B-1 for j<k take history role 3-k+j at the same user row. Both source and destination row
// offsets are computed in the 16x16 face layout. This is a gather, not a whole-tile shift followed by a lane patch.
template <typename Projected, typename H0, typename H1, typename H2>
void read_conv_history(
    uint32_t page,
    uint32_t tile,
    uint32_t slots_l1,
    const Projected& projected,
    const H0& h0,
    const H1& h1,
    const H2& h2) {
    const Noc noc;
    const CoreLocalMem<uint32_t> slots(slots_l1);
    for (uint32_t k = 1; k <= history_rows; ++k) {
        const uint32_t base = (3 * tile + (history_rows - k)) * bf16_tile_bytes, shift = k * lanes;
        for (uint32_t d = shift; d < 32;) {
            const uint32_t s = d - shift;
            uint32_t len = 32 - d;
            len = len < 16 - (d & 15) ? len : 16 - (d & 15);
            len = len < 16 - (s & 15) ? len : 16 - (s & 15);
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_read(
                    projected,
                    slots,
                    len * half_row_bytes,
                    {.page_id = page, .offset_bytes = fused_rows::bf16_row_offset(s) + half * face_bytes},
                    {.offset_bytes = base + fused_rows::bf16_row_offset(d) + half * face_bytes});
            }
            d += len;
        }
        for (uint32_t j = 0; j < k; ++j) {
            for (uint32_t half = 0; half < 2; ++half) {
                read_history_half(
                    history_rows - k + j,
                    page,
                    fused_rows::bf16_row_offset(0) + half * face_bytes,
                    slots_l1,
                    base + fused_rows::bf16_row_offset(j * lanes) + half * face_bytes,
                    h0,
                    h1,
                    h2);
            }
        }
    }
}

template <typename Projected, typename H0, typename H1, typename H2, typename T0, typename T1, typename T2, typename T3>
void read_conv_group(
    uint32_t page,
    uint32_t tile,
    const ConvInputs& l1,
    const Projected& projected,
    const H0& h0,
    const H1& h1,
    const H2& h2,
    const T0& tap0,
    const T1& tap1,
    const T2& tap2,
    const T3& tap3) {
    const Noc noc;
    const CoreLocalMem<uint32_t> projected_l1(l1.projected), slots_l1(l1.slots), taps_l1(l1.taps);
    noc.async_read(
        projected,
        projected_l1,
        projected.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = tile * bf16_tile_bytes});
    read_conv_history(page, tile, l1.slots, projected, h0, h1, h2);
    noc.async_read(
        tap0,
        taps_l1,
        tap0.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 0) * bf16_tile_bytes});
    noc.async_read(
        tap1,
        taps_l1,
        tap1.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 1) * bf16_tile_bytes});
    noc.async_read(
        tap2,
        taps_l1,
        tap2.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 2) * bf16_tile_bytes});
    noc.async_read(
        tap3,
        taps_l1,
        tap3.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 3) * bf16_tile_bytes});
}

// Write one raw projection row and, on the last user's item, the exact-zero role tail. This function is called only
// for a tile owned by the item (v on every head, q/k on the even head of each GQA pair).
template <typename Write>
void write_raw_row(const Write& write, uint32_t page, uint32_t projected_l1, uint32_t source_row, uint32_t lane) {
    const Noc noc;
    const uint32_t src = fused_rows::bf16_row_offset(source_row), dst = fused_rows::bf16_row_offset(lane);
    for (uint32_t half = 0; half < 2; ++half) {
        noc.async_write(
            CoreLocalMem<uint32_t>(projected_l1 + src + half * face_bytes),
            write,
            half_row_bytes,
            {},
            {.page_id = page, .offset_bytes = dst + half * face_bytes});
    }
    if (lane + 1 == lanes) {
        const uint32_t zero = CircularBuffer(cb_zero).get_read_ptr();
        for (uint32_t row = lanes; row < 32; ++row) {
            const uint32_t pad = fused_rows::bf16_row_offset(row);
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(zero + pad + half * face_bytes),
                    write,
                    half_row_bytes,
                    {},
                    {.page_id = page, .offset_bytes = pad + half * face_bytes});
            }
        }
    }
}

// Select role m from the fixed eight-accessor chain at compile time. Unused R=4 roles are compiled out.
template <uint32_t M = 0, typename First, typename... Rest>
void write_selected_row(
    uint32_t m,
    uint32_t page,
    uint32_t projected_l1,
    uint32_t source_row,
    uint32_t lane,
    const First& first,
    const Rest&... rest) {
    if constexpr (M < max_rows) {
        if constexpr (M < rows) {
            if (m == M) {
                write_raw_row(first, page, projected_l1, source_row, lane);
                return;
            }
        }
        if constexpr (sizeof...(Rest) > 0) {
            write_selected_row<M + 1>(m, page, projected_l1, source_row, lane, rest...);
        }
    }
}

template <typename... Writes>
void write_raw_rows(
    uint32_t tile, uint32_t page, uint32_t head, uint32_t lane, const ConvInputs& l1, const Writes&... writes) {
    const bool owns = tile >= qk_tiles || head % (value_heads / qk_heads) == 0;
    if (!owns) {
        return;
    }
    for (uint32_t j = 0; j < rows; ++j) {
        write_selected_row(j, page, l1.projected + tile * bf16_tile_bytes, j * lanes + lane, lane, writes...);
    }
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t projected_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t h0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t h1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t h2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dtna_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t norm_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w4_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w5_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w6_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w7_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);

    constexpr auto projected_args = TensorAccessorArgs<3>();
    constexpr auto h0_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto h1_args = TensorAccessorArgs<h0_args.next_compile_time_args_offset()>();
    constexpr auto h2_args = TensorAccessorArgs<h1_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<h2_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto w0_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto w3_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();
    constexpr auto w4_args = TensorAccessorArgs<w3_args.next_compile_time_args_offset()>();
    constexpr auto w5_args = TensorAccessorArgs<w4_args.next_compile_time_args_offset()>();
    constexpr auto w6_args = TensorAccessorArgs<w5_args.next_compile_time_args_offset()>();
    constexpr auto w7_args = TensorAccessorArgs<w6_args.next_compile_time_args_offset()>();

    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto h0 = TensorAccessor(h0_args, h0_addr);
    const auto h1 = TensorAccessor(h1_args, h1_addr);
    const auto h2 = TensorAccessor(h2_args, h2_addr);
    const auto tap0 = TensorAccessor(tap0_args, tap0_addr);
    const auto tap1 = TensorAccessor(tap1_args, tap1_addr);
    const auto tap2 = TensorAccessor(tap2_args, tap2_addr);
    const auto tap3 = TensorAccessor(tap3_args, tap3_addr);
    const auto dtna = TensorAccessor(dtna_args, dtna_addr);
    const auto norm = TensorAccessor(norm_args, norm_addr);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto w0 = TensorAccessor(w0_args, w0_addr);
    const auto w1 = TensorAccessor(w1_args, w1_addr);
    const auto w2 = TensorAccessor(w2_args, w2_addr);
    const auto w3 = TensorAccessor(w3_args, w3_addr);
    const auto w4 = TensorAccessor(w4_args, w4_addr);
    const auto w5 = TensorAccessor(w5_args, w5_addr);
    const auto w6 = TensorAccessor(w6_args, w6_addr);
    const auto w7 = TensorAccessor(w7_args, w7_addr);
    const Noc noc;

    {
        const uint32_t norm_pages[head_tiles] = {0, 1, 2, 3};
        read_pages(cb_w, norm, norm_pages, head_tiles, bf16_tile_bytes);
        CircularBuffer(cb_zero).reserve_back(1);
        fused_rows::fill_words(CircularBuffer(cb_zero).get_write_ptr(), bf16_tile_bytes / 4, 0);
        CircularBuffer(cb_zero).push_back(1);
        noc.async_read_barrier();
        CircularBuffer(cb_w).push_back(head_tiles);
        CircularBuffer(cb_scaler).reserve_back(2);
        const uint32_t scaler_l1 = CircularBuffer(cb_scaler).get_write_ptr();
        fused_rows::fill_words(scaler_l1, fp32_tile_bytes / 4, 0x3F800000u);
        fused_rows::fill_words(scaler_l1 + fp32_tile_bytes, fp32_tile_bytes / 4, 0x3C000000u);
        CircularBuffer(cb_scaler).push_back(2);
    }

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t qk_head = head / (value_heads / qk_heads);
        uint32_t conv_pages[conv_tiles];
        for (uint32_t c = 0; c < head_tiles; ++c) {
            conv_pages[c] = qk_head * head_tiles + c;
            conv_pages[head_tiles + c] = k_tile0 + qk_head * head_tiles + c;
            conv_pages[qk_tiles + c] = v_tile0 + head * head_tiles + c;
        }

        CircularBuffer(cb_p).reserve_back(conv_tiles);
        CircularBuffer(cb_s).reserve_back(3 * conv_tiles);
        CircularBuffer(cb_t).reserve_back(4 * conv_tiles);
        const ConvInputs conv_l1 = {
            .projected = CircularBuffer(cb_p).get_write_ptr(),
            .slots = CircularBuffer(cb_s).get_write_ptr(),
            .taps = CircularBuffer(cb_t).get_write_ptr()};
        read_conv_group(conv_pages[0], 0, conv_l1, projected, h0, h1, h2, tap0, tap1, tap2, tap3);
        noc.async_read_barrier();
        for (uint32_t t = 0; t < conv_tiles; ++t) {
            if (t + 1 < conv_tiles) {
                read_conv_group(conv_pages[t + 1], t + 1, conv_l1, projected, h0, h1, h2, tap0, tap1, tap2, tap3);
            }
            write_raw_rows(t, conv_pages[t], head, lane, conv_l1, w0, w1, w2, w3, w4, w5, w6, w7);
            noc.async_write_barrier();  // raw Wj reads of cb_p finish before that CB storage is recycled
            noc.async_read_barrier();   // group t+1 and all three slot gathers of group t have landed
            CircularBuffer(cb_p).push_back(1);
            CircularBuffer(cb_s).push_back(3);
            CircularBuffer(cb_t).push_back(4);
        }

        uint32_t z_pages[head_tiles];
        for (uint32_t c = 0; c < head_tiles; ++c) {
            z_pages[c] = z_tile0 + head * head_tiles + c;
        }
        read_pages(cb_z, projected, z_pages, head_tiles, bf16_tile_bytes);
        CircularBuffer(cb_ab).reserve_back(2);
        noc.async_read(
            projected,
            CircularBuffer(cb_ab),
            projected.get_aligned_page_size(),
            {.page_id = a_tile},
            {.offset_bytes = 0});
        noc.async_read(
            projected,
            CircularBuffer(cb_ab),
            projected.get_aligned_page_size(),
            {.page_id = b_tile},
            {.offset_bytes = bf16_tile_bytes});
        const uint32_t dtna_pages[2] = {head, value_heads + head};
        read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
        uint32_t state_pages[block_state_tiles];
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            for (uint32_t c = 0; c < block_tiles; ++c) {
                state_pages[kt * block_tiles + c] =
                    (head * lanes + lane) * head_tiles * head_tiles + kt * head_tiles + c;
            }
        }
        read_pages(cb_state, state, state_pages, block_state_tiles, fp32_tile_bytes);
        noc.async_read_barrier();
        CircularBuffer(cb_z).push_back(head_tiles);
        CircularBuffer(cb_ab).push_back(2);
        CircularBuffer(cb_dtna).push_back(2);
        CircularBuffer(cb_state).push_back(block_state_tiles);

        CircularBuffer(cb_mask).reserve_back(rows);
        const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
        for (uint32_t j = 0; j < rows; ++j) {
            fused_rows::one_hot_row_bf16(mask_l1 + j * bf16_tile_bytes, j * lanes + lane);
        }
        CircularBuffer(cb_mask).push_back(rows);

        CircularBuffer(cb_gall).wait_front(2);
        const CoreLocalMem<volatile uint32_t> gates(CircularBuffer(cb_gall).get_read_ptr());
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t element = fused_rows::face_element(j * lanes + lane, head);
            // One-page streams fit both geometries in the model's residual L1. The compute pops each row after use.
            CircularBuffer(cb_beta).reserve_back(1);
            fill_tile_words(CircularBuffer(cb_beta).get_write_ptr(), gates[element]);
            CircularBuffer(cb_beta).push_back(1);
            CircularBuffer(cb_decay).reserve_back(1);
            fill_tile_words(CircularBuffer(cb_decay).get_write_ptr(), gates[fp32_tile_bytes / 4 + element]);
            CircularBuffer(cb_decay).push_back(1);
        }
        CircularBuffer(cb_gall).pop_front(2);
    }
}
