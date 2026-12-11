// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// frame_stats_reader.cpp with key and value read from the L1 of the cores that computed them (conv_kv_features with
// the L1 output, kernels/conv_kv_writer.cpp) instead of from DRAM: same CBs, beta handling, segments and partial-sum
// inboxes, so the statistics compute and writer are unchanged.
//
// Where a feature tile is (conv_kv_features' work split): conv cores in a list (index i, NoC x, y). A stream
// (head h, column tile c) has P cores first + (h 4 + c) P + j, core j the rows from first_j, n_j = base + (j < extra),
// tile row s of frame f at tile f n_j + s - first_j; v streams start at core v_first, k streams (stream layout) at
// 0. Row layout k: core h RT + s holds tile row s of head h, its 4 tiles of frame f at tile f 4 + c. Tile t is at the
// buffer address + t 2048 on its core.
//
// Compile-time args: the tensor accessor args of beta.
// Common runtime args: features buffer address (twice: k, v), beta address, then RT, k_units, P, base, extra,
// v_first, k_streams, and the conv cores' NoC coordinates (x | y << 16), in list order.
// Runtime args: as frame_stats_reader.cpp.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_k = 0;
constexpr uint32_t cb_v = 1;
constexpr uint32_t cb_bt = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_scratch = 4;
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t FACE_BYTES = 512;  // 16 x 16 bf16
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t FACE_ROW_ELEMS = 16;
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t cb_in[2] = {26, 27};
constexpr uint32_t ACC_TILES = 26;
constexpr uint32_t LAYOUT = 3;  // first layout common arg

inline uint64_t core_addr(uint32_t i, uint32_t addr) {
    const uint32_t xy = get_common_arg_val<uint32_t>(LAYOUT + 7 + i);
    return get_noc_addr(xy & 0xFFFF, xy >> 16, addr);
}
}  // namespace

void kernel_main() {
    const uint32_t feat_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t RT = get_common_arg_val<uint32_t>(LAYOUT);
    const uint32_t k_units = get_common_arg_val<uint32_t>(LAYOUT + 1);
    const uint32_t P = get_common_arg_val<uint32_t>(LAYOUT + 2);
    const uint32_t base = get_common_arg_val<uint32_t>(LAYOUT + 3);
    const uint32_t extra = get_common_arg_val<uint32_t>(LAYOUT + 4);
    const uint32_t v_first = get_common_arg_val<uint32_t>(LAYOUT + 5);
    const bool k_streams = get_common_arg_val<uint32_t>(LAYOUT + 6) != 0;
    const uint32_t rows = get_arg_val<uint32_t>(0);
    const uint32_t rt = get_arg_val<uint32_t>(1);
    const uint32_t row_tile0 = get_arg_val<uint32_t>(2);
    const uint32_t stride_tiles = get_arg_val<uint32_t>(3);
    const uint32_t width = get_arg_val<uint32_t>(4);
    const uint32_t units_per_frame = get_arg_val<uint32_t>(5);
    const uint32_t head0 = get_arg_val<uint32_t>(6);
    const uint32_t heads = get_arg_val<uint32_t>(7);
    const uint32_t BATCH = get_arg_val<uint32_t>(8);
    const uint32_t segments = get_arg_val<uint32_t>(9);

    constexpr auto beta_args = TensorAccessorArgs<0>();

    Noc noc;
    DataflowBuffer k_buf(cb_k);
    DataflowBuffer v_buf(cb_v);
    DataflowBuffer bt_buf(cb_bt);
    DataflowBuffer zero_buf(cb_zero);
    DataflowBuffer scratch(cb_scratch);
    const auto beta = TensorAccessor(beta_args, beta_addr);
    const uint32_t tile_bytes = k_buf.get_entry_size();

    zero_buf.reserve_back(1);
    {
        auto* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_buf.get_write_ptr());
        for (uint32_t i = 0; i < tile_bytes / 4; ++i) {
            z[i] = 0;
        }
    }
    zero_buf.push_back(1);

    scratch.reserve_back(1);  // the two beta faces holding the column, never pushed
    const auto* faces = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch.get_write_ptr());

    DataflowBuffer inbox0(cb_in[0]);
    DataflowBuffer inbox1(cb_in[1]);
    inbox0.reserve_back(ACC_TILES);
    inbox1.reserve_back(ACC_TILES);

    for (uint32_t g = 0; g < segments; ++g) {
        const uint32_t u = get_arg_val<uint32_t>(10 + 5 * g);
        const uint32_t s_first = get_arg_val<uint32_t>(11 + 5 * g);
        const uint32_t s_end = s_first + get_arg_val<uint32_t>(12 + 5 * g);
        const bool finish = get_arg_val<uint32_t>(13 + 5 * g) != 0;
        const uint32_t partials = get_arg_val<uint32_t>(14 + 5 * g);
        const uint32_t head = head0 + u % units_per_frame;
        const bool real_head = head < heads;
        const uint32_t col = head % 32;
        const uint32_t face = col / 16;
        const uint32_t elem = col % 16;
        const uint32_t beta_row_tile = row_tile0 + (u / units_per_frame) * stride_tiles;
        // The features' own frame and (device-local) head of the unit.
        const uint32_t f = u / units_per_frame;
        const uint32_t h = u % units_per_frame;
        for (uint32_t s0 = s_first; s0 < s_end; s0 += BATCH) {
            const uint32_t n = s_end - s0 < BATCH ? s_end - s0 : BATCH;
            k_buf.reserve_back(n * HEAD_TILES);
            v_buf.reserve_back(n * HEAD_TILES);
            bt_buf.reserve_back(n);
            const uint32_t k_l1 = k_buf.get_write_ptr();
            const uint32_t v_l1 = v_buf.get_write_ptr();
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t s = s0 + j;
                // The core of a stream's row block holding row s.
                const uint32_t big = extra * (base + 1);  // rows of the first `extra` cores
                const uint32_t jc = s < big ? s / (base + 1) : extra + (s - big) / base;
                const uint32_t nj = base + (jc < extra ? 1 : 0);
                const uint32_t first = jc < extra ? jc * (base + 1) : big + (jc - extra) * base;
                if (k_streams) {
                    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                        noc_async_read(
                            core_addr((h * HEAD_TILES + c) * P + jc, feat_addr + (f * nj + s - first) * TILE_BYTES),
                            k_l1 + (j * HEAD_TILES + c) * tile_bytes,
                            TILE_BYTES);
                    }
                } else {
                    // k: one read of the row's 4 contiguous tiles.
                    noc_async_read(
                        core_addr(h * RT + s, feat_addr + f * HEAD_TILES * TILE_BYTES),
                        k_l1 + j * HEAD_TILES * tile_bytes,
                        HEAD_TILES * TILE_BYTES);
                }
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    const uint32_t core = v_first + (h * HEAD_TILES + c) * P + jc;
                    noc_async_read(
                        core_addr(core, feat_addr + (f * nj + s - first) * TILE_BYTES),
                        v_l1 + (j * HEAD_TILES + c) * tile_bytes,
                        TILE_BYTES);
                }
                if (real_head) {
                    const uint32_t page = (beta_row_tile + s) * width + head / 32;
                    noc.async_read(
                        beta,
                        scratch,
                        FACE_BYTES,
                        {.page_id = page, .offset_bytes = face * FACE_BYTES},
                        {.offset_bytes = 2 * j * FACE_BYTES});
                    noc.async_read(
                        beta,
                        scratch,
                        FACE_BYTES,
                        {.page_id = page, .offset_bytes = (2 + face) * FACE_BYTES},
                        {.offset_bytes = (2 * j + 1) * FACE_BYTES});
                }
            }
            noc.async_read_barrier();

            for (uint32_t j = 0; j < n; ++j) {
                auto* bt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bt_buf.get_write_ptr() + j * tile_bytes);
                const auto* src = faces + 2 * j * FACE_ELEMS;
                const uint32_t row0 = (s0 + j) * 32;
                for (uint32_t r = 0; r < FACE_ROW_ELEMS; ++r) {
                    bt[r] = real_head && row0 + r < rows ? src[r * FACE_ROW_ELEMS + elem] : 0;
                    bt[FACE_ELEMS + r] =
                        real_head && row0 + 16 + r < rows ? src[FACE_ELEMS + r * FACE_ROW_ELEMS + elem] : 0;
                }
            }
            k_buf.push_back(n * HEAD_TILES);
            v_buf.push_back(n * HEAD_TILES);
            bt_buf.push_back(n);
        }
        if (finish) {
            for (uint32_t p = 0; p < partials; ++p) {
                auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(p));
                noc_semaphore_wait(sem, 1);
                noc_semaphore_set(sem, 0);
                (p == 0 ? inbox0 : inbox1).push_back(ACC_TILES);
            }
        }
    }
}
