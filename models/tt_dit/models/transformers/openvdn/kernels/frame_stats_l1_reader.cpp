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
// 0 with their own split (kP, k_base, k_extra). Row layout k: core h RT + s holds tile row s of head h, its 4 tiles
// of frame f at tile f 4 + c. Tile t is at the buffer address + t 2048 on its core.
//
// Compile-time args: the tensor accessor args of beta, then SKIP (timing probes: 1 reads no features, 2 no beta),
// DEPTH, ORDER.
// Common runtime args: features buffer address (twice: k, v), beta address, then RT, k_units, P, base, extra,
// v_first, k_streams, kP, k_base, k_extra, and the conv cores' NoC coordinates (x | y << 16), in list order.
// Runtime args: as frame_stats_reader.cpp.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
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

inline uint64_t core_addr(uint32_t i, uint32_t addr, uint8_t noc = noc_index) {
    const uint32_t xy = get_common_arg_val<uint32_t>(LAYOUT + 10 + i);
    return get_noc_addr(xy & 0xFFFF, xy >> 16, addr, noc);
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
    const uint32_t kP = get_common_arg_val<uint32_t>(LAYOUT + 7);  // k streams: cores, rows split
    const uint32_t k_base = get_common_arg_val<uint32_t>(LAYOUT + 8);
    const uint32_t k_extra = get_common_arg_val<uint32_t>(LAYOUT + 9);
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
    if constexpr ((get_compile_time_arg_val(beta_args.next_compile_time_args_offset()) & 4) != 0) {
        return;  // timing probe: launch only
    }
    // Timing probes only (wrong results): 1 reads no features, 2 no beta; the buffers are pushed as they are.
    constexpr uint32_t SKIP = get_compile_time_arg_val(beta_args.next_compile_time_args_offset());
    // DEPTH > 0: up to DEPTH rows' feature reads in flight (one transaction id each), the segment's beta read once at
    // its start, instead of BATCH rows per barrier.
    constexpr uint32_t DEPTH = get_compile_time_arg_val(beta_args.next_compile_time_args_offset() + 1);
    // With DEPTH: ROTATE, each core takes its segment's rows from a core-dependent start (wrapping), so cores at the
    // same point of their work read different feature cores; V_NOC1, the v tiles over the other NoC.
    constexpr uint32_t ORDER = get_compile_time_arg_val(beta_args.next_compile_time_args_offset() + 2);
    constexpr bool ROTATE = (ORDER & 1) != 0;
    constexpr bool V_NOC1 = (ORDER & 2) != 0;
    constexpr uint8_t v_noc = V_NOC1 ? 1 - noc_index : noc_index;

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
        // Row s's feature reads into the buffers at `k_l1` / `v_l1`.
        const auto read_row = [&](uint32_t s, uint32_t k_l1, uint32_t v_l1) {
            // The core of a stream's row block holding row s.
            const uint32_t big = extra * (base + 1);  // rows of the first `extra` cores
            const uint32_t jc = s < big ? s / (base + 1) : extra + (s - big) / base;
            const uint32_t nj = base + (jc < extra ? 1 : 0);
            const uint32_t first = jc < extra ? jc * (base + 1) : big + (jc - extra) * base;
            if (k_streams) {
                const uint32_t kbig = k_extra * (k_base + 1);
                const uint32_t kj = s < kbig ? s / (k_base + 1) : k_extra + (s - kbig) / k_base;
                const uint32_t knj = k_base + (kj < k_extra ? 1 : 0);
                const uint32_t kfirst = kj < k_extra ? kj * (k_base + 1) : kbig + (kj - k_extra) * k_base;
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    noc_async_read(
                        core_addr((h * HEAD_TILES + c) * kP + kj, feat_addr + (f * knj + s - kfirst) * TILE_BYTES),
                        k_l1 + c * tile_bytes,
                        TILE_BYTES);
                }
            } else {  // row layout: the row's 4 contiguous tiles
                noc_async_read(
                    core_addr(h * RT + s, feat_addr + f * HEAD_TILES * TILE_BYTES), k_l1, HEAD_TILES * TILE_BYTES);
            }
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                const uint32_t core = v_first + (h * HEAD_TILES + c) * P + jc;
                noc_async_read(
                    core_addr(core, feat_addr + (f * nj + s - first) * TILE_BYTES, v_noc),
                    v_l1 + c * tile_bytes,
                    TILE_BYTES,
                    v_noc);
            }
        };
        // beta^T tile of row s from its two faces at `src` (row 0 of faces 0 and 1; the broadcast reads only row 0).
        const auto build_bt = [&](uint32_t s, const volatile tt_l1_ptr uint16_t* src) {
            auto* bt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bt_buf.get_write_ptr());
            const uint32_t r0 = s * 32;
            for (uint32_t r = 0; r < FACE_ROW_ELEMS; ++r) {
                bt[r] = real_head && r0 + r < rows ? src[r * FACE_ROW_ELEMS + elem] : 0;
                bt[FACE_ELEMS + r] = real_head && r0 + 16 + r < rows ? src[FACE_ELEMS + r * FACE_ROW_ELEMS + elem] : 0;
            }
        };
        if constexpr (DEPTH > 0) {
            constexpr uint32_t BETA_TRID = 15;
            if (real_head && (SKIP & 2) == 0) {
                noc_async_read_set_trid(BETA_TRID);
                for (uint32_t s = s_first; s < s_end; ++s) {
                    const uint32_t page = (beta_row_tile + s) * width + head / 32;
                    for (uint32_t q = 0; q < 2; ++q) {
                        noc.async_read(
                            beta,
                            scratch,
                            FACE_BYTES,
                            {.page_id = page, .offset_bytes = (2 * q + face) * FACE_BYTES},
                            {.offset_bytes = (2 * (s - s_first) + q) * FACE_BYTES});
                    }
                }
            }
            // A row's slot in a buffer, `j` rows past the write pointer (the buffers wrap at row boundaries).
            const auto slot = [](uint32_t cb, uint32_t write_ptr, uint32_t bytes) {
                const auto& itf = get_local_cb_interface(cb);
                uint32_t raw = itf.fifo_wr_ptr + bytes;
                if (raw >= itf.fifo_limit) {
                    raw -= itf.fifo_size;
                }
                return raw + (write_ptr - itf.fifo_wr_ptr);
            };
            const uint32_t row_bytes = HEAD_TILES * tile_bytes;
            bool beta_ready = !(real_head && (SKIP & 2) == 0);
            const uint32_t len = s_end - s_first;
            const uint32_t rot = ROTATE ? (get_absolute_logical_x() * 7 + get_absolute_logical_y() * 3) % len : 0;
            const auto row_at = [&](uint32_t j) { return s_first + (j + rot) % len; };
            uint32_t issued = 0;
            for (uint32_t j = 0; j < len; ++j) {
                const uint32_t s = row_at(j);
                while (issued < len && issued - j < DEPTH) {
                    const uint32_t ahead = issued - j;
                    k_buf.reserve_back((ahead + 1) * HEAD_TILES);
                    v_buf.reserve_back((ahead + 1) * HEAD_TILES);
                    if constexpr ((SKIP & 1) == 0) {
                        noc_async_read_set_trid(issued % DEPTH);
                        if constexpr (V_NOC1) {
                            noc_async_read_set_trid(issued % DEPTH, v_noc);
                        }
                        read_row(
                            row_at(issued),
                            slot(cb_k, k_buf.get_write_ptr(), ahead * row_bytes),
                            slot(cb_v, v_buf.get_write_ptr(), ahead * row_bytes));
                    }
                    ++issued;
                }
                bt_buf.reserve_back(1);
                if (!beta_ready) {
                    noc_async_read_barrier_with_trid(BETA_TRID);
                    beta_ready = true;
                }
                build_bt(s, faces + 2 * (s - s_first) * FACE_ELEMS);
                if constexpr ((SKIP & 1) == 0) {
                    noc_async_read_barrier_with_trid(j % DEPTH);
                    if constexpr (V_NOC1) {
                        noc_async_read_barrier_with_trid(j % DEPTH, v_noc);
                    }
                }
                k_buf.push_back(HEAD_TILES);
                v_buf.push_back(HEAD_TILES);
                bt_buf.push_back(1);
            }
            noc_async_read_set_trid(0);
            if constexpr (V_NOC1) {
                noc_async_read_set_trid(0, v_noc);
            }
        }
        for (uint32_t s0 = s_first; s0 < s_end && DEPTH == 0; s0 += BATCH) {
            const uint32_t n = s_end - s0 < BATCH ? s_end - s0 : BATCH;
            {
                DeviceZoneScopedN("SR-RESERVE");
                k_buf.reserve_back(n * HEAD_TILES);
                v_buf.reserve_back(n * HEAD_TILES);
                bt_buf.reserve_back(n);
            }
            const uint32_t k_l1 = k_buf.get_write_ptr();
            const uint32_t v_l1 = v_buf.get_write_ptr();
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t s = s0 + j;
                if constexpr ((SKIP & 1) == 0) {
                    read_row(s, k_l1 + j * HEAD_TILES * tile_bytes, v_l1 + j * HEAD_TILES * tile_bytes);
                }
                if (real_head && (SKIP & 2) == 0) {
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
            {
                DeviceZoneScopedN("SR-BARRIER");
                noc.async_read_barrier();
            }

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
