// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Block-mode reader (num_rows > 1): q's 8 heads x this row group's rows of this head group, the chunks this S-block
// holds (each shared chunk read once, kept in cb_k_shared for every row; per-row selected chunks streamed through
// cb_k_own in row order) and the masks in the order compute attends them, and on S-block 0 the per-row RoPE tables.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/experimental/deepseek/flash_mqa_decode/device/kernels/flash_mqa_decode_rows_common.hpp"

namespace {

template <typename Reader>
FORCE_INLINE void read_tile_row_pages(
    const Reader& reader, uint32_t first_page, uint32_t num_pages, uint32_t l1, uint32_t page_bytes) {
    for (uint32_t t = 0; t < num_pages; ++t) {
        noc_async_read_page(first_page + t, reader, l1);
        l1 += page_bytes;
    }
}

}  // namespace

#ifndef FMQA_LEADERS
#define FMQA_LEADERS 2
#endif
#ifndef FMQA_PIECES
#define FMQA_PIECES 2
#endif

void kernel_main() {
    constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
    constexpr uint32_t Sk_chunk_t = get_named_compile_time_arg_val("Sk_chunk_t");
    constexpr uint32_t k_chunk_size = get_named_compile_time_arg_val("k_chunk_size");
    constexpr uint32_t num_s_blocks = get_named_compile_time_arg_val("num_s_blocks");
    constexpr uint32_t heads_per_core = get_named_compile_time_arg_val("heads_per_core");
    constexpr uint32_t num_rows = get_named_compile_time_arg_val("num_rows");
    constexpr uint32_t row_groups = get_named_compile_time_arg_val("row_groups");
    constexpr uint32_t group_rows = num_rows / row_groups;
    constexpr bool dense = get_named_compile_time_arg_val("dense_selected") == 1;
    constexpr uint32_t q_row_bytes = get_named_compile_time_arg_val("q_row_bytes");
    constexpr uint32_t ring_capacity = get_named_compile_time_arg_val("ring_capacity");
    constexpr uint32_t max_ring_first_tile_row = get_named_compile_time_arg_val("max_ring_first_tile_row");
    constexpr uint32_t selected_capacity = get_named_compile_time_arg_val("selected_capacity");
    constexpr uint32_t selected_first_tile_row = get_named_compile_time_arg_val("selected_first_tile_row");
    constexpr uint32_t max_selected_first_tile_row = get_named_compile_time_arg_val("max_selected_first_tile_row");
    constexpr uint32_t rope_tiles = get_named_compile_time_arg_val("rope_tiles");
    constexpr uint32_t cs_face_bytes = get_named_compile_time_arg_val("cs_face_bytes");
    constexpr uint32_t cb_q_rm = get_named_compile_time_arg_val("cb_q_rm");
    constexpr uint32_t cb_k_shared = get_named_compile_time_arg_val("cb_k_shared");
    constexpr uint32_t cb_k_own = get_named_compile_time_arg_val("cb_k_own");
    constexpr uint32_t cb_mask = get_named_compile_time_arg_val("cb_mask");
    constexpr uint32_t cb_lengths = get_named_compile_time_arg_val("cb_lengths");
    constexpr uint32_t cb_lengths_scratch = get_named_compile_time_arg_val("cb_lengths_scratch");
    constexpr uint32_t cb_cs = get_named_compile_time_arg_val("cb_cs");
    constexpr uint32_t cb_cs_raw = get_named_compile_time_arg_val("cb_cs_raw");
    constexpr uint32_t q_semaphore_id = get_named_compile_time_arg_val("q_semaphore_id");
    constexpr uint32_t kv_semaphore_id = get_named_compile_time_arg_val("kv_semaphore_id");
    constexpr uint32_t num_head_groups = get_named_compile_time_arg_val("num_head_groups");
    // One row per core: every chunk stays in cb_k_shared, and the cores that need a chunk (this S-block of every
    // head group, and of every row group for a chunk shared by rows) each read a slice of it from DRAM and write
    // the slice to the others, so DRAM serves each chunk once.
    constexpr bool share_reads = get_named_compile_time_arg_val("share_reads") == 1;
    // Rows of independent sessions (a B=4 batch step, see flash_mqa_decode_rows_common.hpp): one row per row group,
    // each with its own p, ring and dense rows, so no chunk is shared between row groups.
    constexpr bool independent = get_named_compile_time_arg_val("independent_rows") == 1;
    constexpr bool bidirectional = get_named_compile_time_arg_val("bidirectional_rows") == 1;
    static_assert(!independent || (share_reads && group_rows == 1), "independent rows run one row per row group");
    constexpr uint32_t num_lengths_words = flash_mqa_decode_rows::lengths_words(num_rows, independent);

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto kv_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto selected_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto lengths_args = TensorAccessorArgs<selected_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<lengths_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto new_kv_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    uint32_t arg_idx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t kv_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t selected_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t lengths_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cos_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sin_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t new_kv_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t s_block = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t head_group = get_arg_val<uint32_t>(arg_idx++);
    // This core attends rows row_group, row_group + row_groups, ...
    const uint32_t row_group = get_arg_val<uint32_t>(arg_idx++);
    // NoC (x, y) of the S-blocks of this head group and row group, in S-block order; then of this S-block in every
    // (head group, row group), in order head_group * row_groups + row_group.
    const uint32_t block_noc_xy_idx = arg_idx;
    const uint32_t peer_noc_xy_idx = arg_idx + 2 * num_s_blocks;

    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;

    // lengths: [p, ring_first_row, selected_first_row, 0, n_0 .. n_{R-1}] (independent rows: see lengths_words).
    const auto lengths_reader = TensorAccessor(lengths_args, lengths_addr);
    const uint32_t lengths_l1 = get_write_ptr(cb_lengths_scratch);
    // Transaction id 1 for the lengths, so the early q / table reads below need not be waited for with them.
    noc_async_read_set_trid(1);
    noc_async_read(lengths_reader.get_noc_addr(0), lengths_l1, num_lengths_words * sizeof(uint32_t));
    // Sliding layers with one ring in kv (ring_first_row is always 0): once the window is full, S-block
    // b <= W / kc attends exactly one chunk, ring chunk b or (b == W / kc) the staging chunk. The leaders of the
    // column helping column b (S-block b + helper_offset; 0: column b itself) read their slice of the guessed chunk
    // before the lengths arrive, multicast it to column b and count it there; when the lengths contradict the guess
    // (window not yet full) they re-read the right chunk and count it again, and column b waits for both counts.
    constexpr uint32_t helper_offset = get_named_compile_time_arg_val("helper_offset");
    constexpr uint32_t spec_num_leaders = FMQA_LEADERS;
    constexpr uint32_t spec_peers = num_head_groups * row_groups;
    constexpr bool speculate = share_reads && !independent && selected_capacity == 0 && max_ring_first_tile_row == 0 &&
                               spec_peers % spec_num_leaders == 0;
    constexpr uint32_t spec_ring_chunks = ring_capacity / k_chunk_size;
    const uint32_t spec_me = head_group * row_groups + row_group;
    const bool spec_helper = speculate && s_block >= helper_offset && s_block <= helper_offset + spec_ring_chunks;
    const uint32_t spec_g = s_block - helper_offset;  // the helped column's chunk (helpers only)
    const bool spec_leader =
        spec_helper && spec_me % (spec_peers / spec_num_leaders) == spec_peers / spec_num_leaders - 1;
    // A helper inside the helped column multicasts with loopback, one outside it plainly.
    auto spec_multicast = [&](uint32_t src, uint64_t dst, uint32_t bytes) {
        if constexpr (helper_offset == 0) {
            noc_async_write_multicast_loopback_src(src, dst, bytes, spec_peers);
        } else {
            noc_async_write_multicast(src, dst, bytes, spec_peers);
        }
    };
    // NoC (x, y) of the helped column, in (head group, row group) order.
    const uint32_t helped_noc_xy_idx = block_noc_xy_idx + 2 * num_s_blocks + 2 * spec_peers;
    if (spec_leader) {
        constexpr uint32_t slice_tiles = k_chunk_tiles / spec_num_leaders;
        constexpr uint32_t piece_tiles = slice_tiles / FMQA_PIECES;
        const uint32_t first = spec_me / (spec_peers / spec_num_leaders) * slice_tiles;
        cb_reserve_back(cb_k_shared, k_chunk_tiles);
        const uint32_t l1 = get_write_ptr(cb_k_shared);
        const uint32_t tb = get_tile_size(cb_k_shared);
        const auto spec_kv = TensorAccessor(kv_args, kv_addr);
        const auto spec_new = TensorAccessor(new_kv_args, new_kv_addr);
        for (uint32_t i = 0; i < FMQA_PIECES; ++i) {
            noc_async_read_set_trid(3 + i);
            for (uint32_t t = first + i * piece_tiles; t < first + (i + 1) * piece_tiles; ++t) {
                if (spec_g < spec_ring_chunks) {
                    noc_async_read_page(spec_g * Sk_chunk_t * DHt + t, spec_kv, l1 + t * tb);
                } else {
                    noc_async_read_page(t % DHt, spec_new, l1 + t * tb);
                }
            }
        }
    }
    noc_async_read_set_trid(2);
    constexpr uint32_t cs_faces_bytes = 2 * cs_face_bytes;
    if constexpr (share_reads) {
        // S-block 0 (always active) issues the group's q rows and the RoPE tables with the lengths: none of them
        // depends on the lengths. Waited for with the first K chunk.
        if (s_block == 0) {
            cb_reserve_back(cb_q_rm, group_rows * DHt);
            const auto q_reader = TensorAccessor(q_args, q_addr);
            uint32_t q_l1 = get_write_ptr(cb_q_rm);
            for (uint32_t j = row_group; j < num_rows; j += row_groups) {
                for (uint32_t h = 0; h < heads_per_core; ++h) {
                    noc_async_read(
                        q_reader.get_noc_addr((head_group * heads_per_core + h) * num_rows + j), q_l1, q_row_bytes);
                    q_l1 += q_row_bytes;
                }
            }
            const auto cos_reader = TensorAccessor(cos_args, cos_addr);
            const auto sin_reader = TensorAccessor(sin_args, sin_addr);
            const uint32_t raw = get_write_ptr(cb_cs_raw);
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                noc_async_read(cos_reader.get_noc_addr(t), raw + t * cs_faces_bytes, cs_faces_bytes);
                noc_async_read(sin_reader.get_noc_addr(t), raw + (rope_tiles + t) * cs_faces_bytes, cs_faces_bytes);
            }
        }
    }
    noc_async_read_set_trid(0);
    // Multicast the guessed slice as it lands and count it at once (a core whose lengths contradict the guess waits
    // for a second count, the re-read). S-block 0's leaders do it after handing q to their group.
    auto spec_publish = [&]() {
        // Multicast the guessed slice as it lands (the peers count it only once the lengths confirm it).
        constexpr uint32_t slice_tiles = k_chunk_tiles / spec_num_leaders;
        constexpr uint32_t piece_tiles = slice_tiles / FMQA_PIECES;
        const uint32_t first = spec_me / (spec_peers / spec_num_leaders) * slice_tiles;
        const uint32_t l1 = get_write_ptr(cb_k_shared);
        const uint32_t tb = get_tile_size(cb_k_shared);
        const uint32_t pidx = helped_noc_xy_idx;
        uint32_t x0 = get_arg_val<uint32_t>(pidx), y0 = get_arg_val<uint32_t>(pidx + 1);
        uint32_t x1 = get_arg_val<uint32_t>(pidx + 2 * (spec_peers - 1));
        uint32_t y1 = get_arg_val<uint32_t>(pidx + 2 * (spec_peers - 1) + 1);
        if (noc_index == 1) {
            const uint32_t tx = x0, ty = y0;
            x0 = x1;
            y0 = y1;
            x1 = tx;
            y1 = ty;
        }
        for (uint32_t i = 0; i < FMQA_PIECES; ++i) {
            noc_async_read_barrier_with_trid(3 + i);
            const uint32_t a = l1 + (first + i * piece_tiles) * tb;
            spec_multicast(a, get_noc_multicast_addr(x0, y0, x1, y1, a), piece_tiles * tb);
        }
        // Counted right away: a core whose lengths contradict the guess waits for a second count (the re-read).
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(kv_semaphore_id);
        for (uint32_t c = 0; c < spec_peers; ++c) {
            noc_semaphore_inc(
                get_noc_addr(get_arg_val<uint32_t>(pidx + 2 * c), get_arg_val<uint32_t>(pidx + 2 * c + 1), sem), 1);
        }
        noc_async_atomic_barrier();
    };
    if (spec_leader && s_block != 0) {
        spec_publish();
    }
    noc_async_read_barrier_with_trid(1);
    volatile tt_l1_ptr uint32_t* lengths_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lengths_l1);
    const flash_mqa_decode_rows::RowLengths lens_in =
        flash_mqa_decode_rows::parse_lengths(lengths_ptr, num_rows, independent, row_group);
    const uint32_t p = lens_in.p;
    const flash_mqa_decode_rows::Plan plan = flash_mqa_decode_rows::make_plan(
        num_rows,
        ring_capacity,
        k_chunk_size,
        selected_capacity,
        dense,
        p,
        lens_in.n,
        row_group,
        row_groups,
        independent,
        bidirectional,
        lens_in.new_keys);
    const uint32_t ring_first_tile_row =
        flash_mqa_decode::min_u32(lens_in.ring_first_row / 32, max_ring_first_tile_row);
    const uint32_t selected_base_tile_row =
        selected_first_tile_row +
        flash_mqa_decode::min_u32(lens_in.selected_first_row / 32, max_selected_first_tile_row);
    cb_reserve_back(cb_lengths, 1);
    volatile tt_l1_ptr uint32_t* compute_lengths =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_lengths));
    compute_lengths[0] = p;
    for (uint32_t j = 0; j < num_rows; ++j) {
        compute_lengths[1 + j] = plan.n[j];
    }
    compute_lengths[1 + num_rows] = lens_in.new_keys;
    cb_push_back(cb_lengths, 1);

    uint32_t max_len = 0;
    for (uint32_t j = row_group; j < num_rows; j += row_groups) {
        const uint32_t len = flash_mqa_decode_rows::row_len(plan, j);
        max_len = len > max_len ? len : max_len;
    }
    if (spec_leader) {
        const bool hit = spec_g < plan.ring_chunks ? spec_g < spec_ring_chunks
                                                   : spec_g == plan.ring_chunks && spec_g == spec_ring_chunks;
        if (!hit && spec_g < max_len) {
            constexpr uint32_t slice_tiles = k_chunk_tiles / spec_num_leaders;
            const uint32_t first = spec_me / (spec_peers / spec_num_leaders) * slice_tiles;
            const uint32_t l1 = get_write_ptr(cb_k_shared);
            const uint32_t tb = get_tile_size(cb_k_shared);
            const auto kv_r = TensorAccessor(kv_args, kv_addr);
            const auto new_r = TensorAccessor(new_kv_args, new_kv_addr);
            noc_async_write_barrier();  // the guess's multicasts read the slot as their source
            for (uint32_t t = first; t < first + slice_tiles; ++t) {
                if (spec_g < plan.ring_chunks) {
                    noc_async_read_page(spec_g * Sk_chunk_t * DHt + t, kv_r, l1 + t * tb);
                } else {
                    noc_async_read_page(t % DHt, new_r, l1 + t * tb);
                }
            }
            noc_async_read_barrier();
            const uint32_t pidx = helped_noc_xy_idx;
            uint32_t x0 = get_arg_val<uint32_t>(pidx), y0 = get_arg_val<uint32_t>(pidx + 1);
            uint32_t x1 = get_arg_val<uint32_t>(pidx + 2 * (spec_peers - 1));
            uint32_t y1 = get_arg_val<uint32_t>(pidx + 2 * (spec_peers - 1) + 1);
            if (noc_index == 1) {
                const uint32_t tx = x0, ty = y0;
                x0 = x1;
                y0 = y1;
                x1 = tx;
                y1 = ty;
            }
            const uint32_t a = l1 + first * tb;
            spec_multicast(a, get_noc_multicast_addr(x0, y0, x1, y1, a), slice_tiles * tb);
            noc_async_write_barrier();
            const uint32_t sem = get_semaphore(kv_semaphore_id);
            for (uint32_t c = 0; c < spec_peers; ++c) {
                noc_semaphore_inc(
                    get_noc_addr(get_arg_val<uint32_t>(pidx + 2 * c), get_arg_val<uint32_t>(pidx + 2 * c + 1), sem), 1);
            }
            noc_async_atomic_barrier();
        }
    }
    if (s_block >= max_len) {
        if (speculate && s_block <= spec_ring_chunks) {
            // The guessed chunk was counted on this core too: consume the counts before leaving.
            volatile tt_l1_ptr uint32_t* sem =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kv_semaphore_id));
            noc_semaphore_wait_min(sem, spec_num_leaders);
            noc_semaphore_set(sem, 0);
        }
        if (spec_leader) {
            noc_async_read_barrier();  // the speculative reads and multicasts must land before the kernel ends
            noc_async_write_barrier();
        }
        return;
    }

    // S-block 0: per row j, rope_tiles (8, 32) tiles whose words are (cos, sin) of the row's even columns, one copy
    // per head (the format rope_sfpu_inplace_fused_rows reads). The first two faces of each cos / sin tile are read
    // whole (DRAM reads keep their 64 B alignment); row j's 16 columns of face f sit at f * face + 32 j.
    constexpr uint32_t faces_bytes = 2 * cs_face_bytes;
    const uint32_t raw_addr = get_write_ptr(cb_cs_raw);
    auto issue_rope_reads = [&]() {
        const auto cos_reader = TensorAccessor(cos_args, cos_addr);
        const auto sin_reader = TensorAccessor(sin_args, sin_addr);
        for (uint32_t t = 0; t < rope_tiles; ++t) {
            noc_async_read(cos_reader.get_noc_addr(t), raw_addr + t * faces_bytes, faces_bytes);
            noc_async_read(sin_reader.get_noc_addr(t), raw_addr + (rope_tiles + t) * faces_bytes, faces_bytes);
        }
    };
    auto build_rope_tables = [&]() {
        const volatile tt_l1_ptr uint32_t* raw_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_addr);
        for (uint32_t j = row_group; j < num_rows; j += row_groups) {
            cb_reserve_back(cb_cs, rope_tiles);
            volatile tt_l1_ptr uint32_t* cs_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cs));
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t row_off = (f * cs_face_bytes + j * 32) / sizeof(uint32_t);
                    const uint32_t cos_off = t * faces_bytes / sizeof(uint32_t) + row_off;
                    const uint32_t sin_off = (rope_tiles + t) * faces_bytes / sizeof(uint32_t) + row_off;
                    const uint32_t dst_face_off = (t * 2 + f) * (heads_per_core * 8);
                    for (uint32_t k = 0; k < 8; ++k) {
                        const uint32_t w = (raw_ptr[cos_off + k] & 0xFFFFu) | ((raw_ptr[sin_off + k] & 0xFFFFu) << 16);
                        for (uint32_t r = 0; r < heads_per_core; ++r) {
                            cs_ptr[dst_face_off + r * 8 + k] = w;
                        }
                    }
                }
            }
            cb_push_back(cb_cs, rope_tiles);
        }
    };

    // q and (S-block 0) the RoPE tables; S-block 0 reads q and hands it to the group's other active S-blocks, so q's
    // core serves one read per group. One row per core (share_reads): issued before the K chunks and handed over
    // after the first one. Otherwise read before the K chunks (compute drains the own-chunk FIFO only after q).
    auto read_q_and_tables = [&]() {
        // q: block i holds the 8 heads of the group's row i (rows (head_group * 8 + h) * R + j). S-block 0 reads it and
        // writes it to the group's other active S-blocks, so q's cores serve one read per group, not one per core.
        {
            const uint32_t active_blocks = max_len < num_s_blocks ? max_len : num_s_blocks;
            constexpr uint32_t q_bytes = group_rows * heads_per_core * q_row_bytes;
            cb_reserve_back(cb_q_rm, group_rows * DHt);
            const uint32_t q_base = get_write_ptr(cb_q_rm);
            const uint32_t q_sem_addr = get_semaphore(q_semaphore_id);
            if (s_block == 0) {
                const auto q_reader = TensorAccessor(q_args, q_addr);
                uint32_t q_l1 = q_base;
                for (uint32_t j = row_group; j < num_rows; j += row_groups) {
                    for (uint32_t h = 0; h < heads_per_core; ++h) {
                        noc_async_read(
                            q_reader.get_noc_addr((head_group * heads_per_core + h) * num_rows + j), q_l1, q_row_bytes);
                        q_l1 += q_row_bytes;
                    }
                }
                noc_async_read_barrier();
                for (uint32_t b = 1; b < active_blocks; ++b) {
                    const uint32_t x = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b);
                    const uint32_t y = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b + 1);
                    noc_async_write(q_base, get_noc_addr(x, y, q_base), q_bytes);
                }
                noc_async_write_barrier();
                for (uint32_t b = 1; b < active_blocks; ++b) {
                    const uint32_t x = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b);
                    const uint32_t y = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b + 1);
                    noc_semaphore_inc(get_noc_addr(x, y, q_sem_addr), 1);
                }
                noc_async_atomic_barrier();
            } else {
                volatile tt_l1_ptr uint32_t* q_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q_sem_addr);
                noc_semaphore_wait(q_sem, 1);
                noc_semaphore_set(q_sem, 0);
            }
            cb_push_back(cb_q_rm, group_rows * DHt);
        }

        if (s_block == 0) {
            issue_rope_reads();
            noc_async_read_barrier();
            build_rope_tables();
        }
    };
    if constexpr (!share_reads) {
        read_q_and_tables();
    } else {
        // S-block 0 read the group's q rows and the tables with the lengths; q is handed to the group after the
        // first K chunk.
        if (s_block != 0) {
            cb_reserve_back(cb_q_rm, group_rows * DHt);
        }
    }

    const auto kv_reader = TensorAccessor(kv_args, kv_addr);
    const auto selected_reader = TensorAccessor(selected_args, selected_addr);
    const auto new_kv_reader = TensorAccessor(new_kv_args, new_kv_addr);
    const uint32_t k_tile_bytes = get_tile_size(cb_k_shared);

    // Reads tiles [t0, t1) of chunk g (row j's own chunk when g is past the shared ones) to the chunk at l1.
    auto read_chunk = [&](uint32_t g, uint32_t j, uint32_t l1, uint32_t t0, uint32_t t1) {
        uint32_t first_page;
        if (g < plan.ring_chunks) {
            first_page = (ring_first_tile_row + g * Sk_chunk_t) * DHt;
        } else if (g == plan.ring_chunks) {
            // The new rows' tile row, then copies of it for the chunk's other tile rows (finite, masked off).
            for (uint32_t t = t0; t < t1; ++t) {
                noc_async_read_page(t % DHt, new_kv_reader, l1 + t * k_tile_bytes);
            }
            return;
        } else {
            const uint32_t i = g - plan.ring_chunks - 1;
            const uint32_t row_block = dense ? 0 : j * (selected_capacity / 32);
            first_page = (selected_base_tile_row + row_block + i * Sk_chunk_t) * DHt;
        }
        if (g < plan.ring_chunks) {
            read_tile_row_pages(kv_reader, first_page + t0, t1 - t0, l1 + t0 * k_tile_bytes, k_tile_bytes);
        } else {
            read_tile_row_pages(selected_reader, first_page + t0, t1 - t0, l1 + t0 * k_tile_bytes, k_tile_bytes);
        }
    };

    if constexpr (share_reads) {
        const uint32_t j = row_group;
        const uint32_t len = flash_mqa_decode_rows::row_len(plan, j);
        uint32_t lens[num_rows];
        for (uint32_t r = 0; r < num_rows; ++r) {
            lens[r] = flash_mqa_decode_rows::row_len(plan, r);
        }
        const uint32_t kv_sem_addr = get_semaphore(kv_semaphore_id);
        volatile tt_l1_ptr uint32_t* kv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kv_sem_addr);
        constexpr uint32_t num_peers_max = num_head_groups * row_groups;
        const uint32_t me = head_group * row_groups + row_group;
        uint32_t expected = 0;
        const uint32_t active_blocks = max_len < num_s_blocks ? max_len : num_s_blocks;
        constexpr uint32_t q_bytes = group_rows * heads_per_core * q_row_bytes;
        const uint32_t q_sem_addr = get_semaphore(q_semaphore_id);
        auto signal_q = [&]() {
            for (uint32_t b = 1; b < active_blocks; ++b) {
                const uint32_t x = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b);
                const uint32_t y = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b + 1);
                noc_semaphore_inc(get_noc_addr(x, y, q_sem_addr), 1);
            }
            noc_async_atomic_barrier();
        };
        if (s_block == 0) {
            // q and the tables (issued with the lengths, transaction id 2) are in: hand q to the group's other active
            // S-blocks. The tables are built after the K chunks (compute needs them only in the tail).
            noc_async_read_barrier_with_trid(2);
            const uint32_t q_base = get_write_ptr(cb_q_rm);
            for (uint32_t b = 1; b < active_blocks; ++b) {
                const uint32_t x = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b);
                const uint32_t y = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * b + 1);
                noc_async_write(q_base, get_noc_addr(x, y, q_base), q_bytes);
            }
            noc_async_write_barrier();
            signal_q();
            cb_push_back(cb_q_rm, group_rows * DHt);
            if (spec_leader) {
                spec_publish();
            }
        }
        for (uint32_t g = s_block; g < len; g += num_s_blocks) {
            // Row r needs chunk g if g < len(r) and the chunk is shared by rows or r is this row. Independent rows read
            // their own ring, dense rows and staging copy: only this row group's cores share a chunk.
            const bool shared_index = !independent && (g <= plan.ring_chunks || dense);
            // Sliding layers (no selected rows): every core of the column needs every chunk, so one leader (head group
            // 0, row group 0) reads it from DRAM in pieces and multicasts each piece as it lands, then publishes the
            // chunk count on the column's kv semaphores; the others only wait.
            constexpr bool leader_mode = selected_capacity == 0 && !independent;
            constexpr uint32_t num_leaders = FMQA_LEADERS;
            constexpr uint32_t num_pieces = FMQA_PIECES;
            static_assert(k_chunk_tiles % (num_leaders * num_pieces) == 0 && num_peers_max % num_leaders == 0);
            uint32_t peers = 0;
            uint32_t my_index = 0;
            for (uint32_t c = 0; c < num_peers_max; ++c) {
                const uint32_t r = c % row_groups;
                if (g < lens[r] && (shared_index || r == row_group)) {
                    if (c == me) {
                        my_index = peers;
                    }
                    ++peers;
                }
            }
            cb_reserve_back(cb_k_shared, k_chunk_tiles);
            const uint32_t l1 = get_write_ptr(cb_k_shared);
            if constexpr (leader_mode) {
                peers = 1;
                uint32_t x0 = get_arg_val<uint32_t>(peer_noc_xy_idx);
                uint32_t y0 = get_arg_val<uint32_t>(peer_noc_xy_idx + 1);
                uint32_t x1 = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * (num_peers_max - 1));
                uint32_t y1 = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * (num_peers_max - 1) + 1);
                if (noc_index == 1) {
                    const uint32_t tx = x0, ty = y0;
                    x0 = x1;
                    y0 = y1;
                    x1 = tx;
                    y1 = ty;
                }
                // num_leaders cores spread over the column each read a 1 / num_leaders slice in pieces, multicast
                // each piece as it lands, then count the slice on every core's kv semaphore.
                const bool spec_chunk = speculate && g == s_block && s_block <= spec_ring_chunks;
                const bool spec_hit =
                    spec_chunk &&
                    (g < plan.ring_chunks ? g < spec_ring_chunks : g == plan.ring_chunks && g == spec_ring_chunks);
                // A guessed chunk was counted once already; a wrong guess is counted again after the re-read.
                expected += spec_chunk && !spec_hit ? 2 * num_leaders : num_leaders;
                constexpr uint32_t leader_stride = num_peers_max / num_leaders;
                if (me % leader_stride == leader_stride - 1 && !spec_chunk) {
                    const uint32_t leader = me / leader_stride;
                    constexpr uint32_t slice_tiles = k_chunk_tiles / num_leaders;
                    constexpr uint32_t piece_tiles = slice_tiles / num_pieces;
                    const uint32_t first = leader * slice_tiles;
                    {
                        for (uint32_t i = 0; i < num_pieces; ++i) {
                            noc_async_read_set_trid(3 + i);
                            read_chunk(g, j, l1, first + i * piece_tiles, first + (i + 1) * piece_tiles);
                        }
                    }
                    noc_async_read_set_trid(0);
                    for (uint32_t i = 0; i < num_pieces; ++i) {
                        noc_async_read_barrier_with_trid(3 + i);
                        const uint32_t a = l1 + (first + i * piece_tiles) * k_tile_bytes;
                        noc_async_write_multicast_loopback_src(
                            a, get_noc_multicast_addr(x0, y0, x1, y1, a), piece_tiles * k_tile_bytes, num_peers_max);
                    }
                    noc_async_write_barrier();
                    for (uint32_t c = 0; c < num_peers_max; ++c) {
                        const uint32_t x = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * c);
                        const uint32_t y = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * c + 1);
                        noc_semaphore_inc(get_noc_addr(x, y, kv_sem_addr), 1);
                    }
                    noc_async_atomic_barrier();
                }
                noc_semaphore_wait_min(kv_sem, expected);
            }
            const uint32_t t0 = my_index * k_chunk_tiles / peers;
            const uint32_t t1 = (my_index + 1) * k_chunk_tiles / peers;
            if constexpr (!leader_mode) {
                read_chunk(g, j, l1, t0, t1);
            }
            noc_async_read_barrier();
            if (peers > 1) {
                if (shared_index) {
                    // The peers are (a subset of) this S-block's column of cores: one multicast of the slice to the
                    // column (cores that do not need the chunk get it in an unused slot).
                    uint32_t x0 = get_arg_val<uint32_t>(peer_noc_xy_idx);
                    uint32_t y0 = get_arg_val<uint32_t>(peer_noc_xy_idx + 1);
                    uint32_t x1 = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * (num_peers_max - 1));
                    uint32_t y1 = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * (num_peers_max - 1) + 1);
                    if (noc_index == 1) {
                        const uint32_t tx = x0, ty = y0;
                        x0 = x1;
                        y0 = y1;
                        x1 = tx;
                        y1 = ty;
                    }
                    noc_async_write_multicast_loopback_src(
                        l1 + t0 * k_tile_bytes,
                        get_noc_multicast_addr(x0, y0, x1, y1, l1 + t0 * k_tile_bytes),
                        (t1 - t0) * k_tile_bytes,
                        num_peers_max);
                } else {
                    for (uint32_t c = 0; c < num_peers_max; ++c) {
                        const uint32_t r = c % row_groups;
                        if (c != me && g < lens[r] && r == row_group) {
                            const uint32_t x = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * c);
                            const uint32_t y = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * c + 1);
                            noc_async_write(
                                l1 + t0 * k_tile_bytes,
                                get_noc_addr(x, y, l1 + t0 * k_tile_bytes),
                                (t1 - t0) * k_tile_bytes);
                        }
                    }
                }
                noc_async_write_barrier();
                for (uint32_t c = 0; c < num_peers_max; ++c) {
                    const uint32_t r = c % row_groups;
                    if (c != me && g < lens[r] && (shared_index || r == row_group)) {
                        const uint32_t x = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * c);
                        const uint32_t y = get_arg_val<uint32_t>(peer_noc_xy_idx + 2 * c + 1);
                        noc_semaphore_inc(get_noc_addr(x, y, kv_sem_addr), 1);
                    }
                }
                noc_async_atomic_barrier();
                expected += peers - 1;
                noc_semaphore_wait_min(kv_sem, expected);
            }
            if (g == s_block && s_block != 0) {
                volatile tt_l1_ptr uint32_t* q_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q_sem_addr);
                noc_semaphore_wait(q_sem, 1);
                noc_semaphore_set(q_sem, 0);
                cb_push_back(cb_q_rm, group_rows * DHt);
            }
            cb_push_back(cb_k_shared, k_chunk_tiles);
        }
        noc_semaphore_set(kv_sem, 0);
        if (s_block == 0) {
            build_rope_tables();
        }
    }
    // Shared chunks: every index of this S-block below shared_len, once.
    for (uint32_t g = s_block; !share_reads && g < plan.shared_len; g += num_s_blocks) {
        cb_reserve_back(cb_k_shared, k_chunk_tiles);
        read_chunk(g, 0, get_write_ptr(cb_k_shared), 0, k_chunk_tiles);
        noc_async_read_barrier();
        cb_push_back(cb_k_shared, k_chunk_tiles);
    }

    // Per row, in compute's order: each chunk's mask (when partial), and the row's own chunks.
    for (uint32_t j = row_group; j < num_rows; j += row_groups) {
        const uint32_t len = flash_mqa_decode_rows::row_len(plan, j);
        const int32_t ring_a = flash_mqa_decode_rows::ring_interval_start(plan, j);
        for (uint32_t g = s_block; g < len; g += num_s_blocks) {
            const uint32_t valid = flash_mqa_decode_rows::valid_rows(plan, j, g);
            if (valid < k_chunk_size) {
                // One bf16 per key: 0 for an attended key, -inf otherwise.
                cb_reserve_back(cb_mask, 1);
                volatile tt_l1_ptr uint16_t* mask_ptr =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_mask));
                if (g < plan.ring_chunks) {
                    for (uint32_t i = 0; i < k_chunk_size; ++i) {
                        mask_ptr[i] =
                            flash_mqa_decode_rows::ring_key_valid(plan, ring_a, g * k_chunk_size + i) ? 0 : 0xFF80;
                    }
                } else if (g == plan.ring_chunks) {
                    // The staging chunk: rows 0 .. j of a block, row j alone for independent rows.
                    for (uint32_t i = 0; i < k_chunk_size; ++i) {
                        mask_ptr[i] = flash_mqa_decode_rows::staging_key_valid(plan, j, i) ? 0 : 0xFF80;
                    }
                } else {
                    // The selected chunks attend a prefix of their keys.
                    for (uint32_t i = 0; i < k_chunk_size; ++i) {
                        mask_ptr[i] = i < valid ? 0 : 0xFF80;
                    }
                }
                cb_push_back(cb_mask, 1);
            }
            if (!share_reads && g >= plan.shared_len) {
                cb_reserve_back(cb_k_own, k_chunk_tiles);
                read_chunk(g, j, get_write_ptr(cb_k_own), 0, k_chunk_tiles);
                noc_async_read_barrier();
                cb_push_back(cb_k_own, k_chunk_tiles);
            }
        }
    }
}
