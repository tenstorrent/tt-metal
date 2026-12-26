// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for indexer_score: drains compute's output and scatters it row-major (page = row; future keys
// pre-stamped -inf). Loops num_out_groups planes (page offset g*Sq). block_size==0: scatter each untilized
// KC strip's 32 rows. block_size>0: extract per-query block maxes from the pooled tiles' col 0, force each
// query's own block to +inf, scatter (forced-local block / sparse_local_block).

#include "indexer_score_runtime_args.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tile_constants.h"

#include "indexer_score_common.hpp"  // shared CB indices, compile-time dims, work-unit walk
#include "indexer_score_metadata.hpp"

constexpr uint32_t page_bytes = get_named_compile_time_arg_val("out_page_bytes");  // row-major page = one output row
// Shard-major physical -> logical output mapping (fused ring only).
constexpr bool shard_block_cyclic = fused_ring_enabled && get_named_compile_time_arg_val("block_cyclic") != 0;
constexpr uint32_t shard_chunk_local = get_named_compile_time_arg_val("block_cyclic_run");
constexpr uint32_t shard_key_stripes = get_named_compile_time_arg_val("key_stripes");
constexpr uint32_t shard_physical_sp = get_named_compile_time_arg_val("physical_sp");
// Trace-safe metadata: the reader publishes the derived bounds to cb_meta_writer.
constexpr uint32_t metadata_kind = get_named_compile_time_arg_val("metadata_mode");
constexpr bool chunk_start_from_metadata = metadata_kind != indexer_metadata_kind::Off;
constexpr uint32_t cb_meta_writer = get_named_compile_time_arg_val("cb_meta_writer");
constexpr auto out_args = TensorAccessorArgs<num_common_ct_args>();

constexpr uint32_t frag_bytes = tt::constants::TILE_WIDTH * sizeof(uint16_t);  // one bf16 tile row

// Non-posted writes can hang the chip under other DRAM traffic, so writes to DRAM are posted, and write barriers are
// replaced by waiting for the posted writes to be flushed. Posted writes return no acks, so to make sure the output
// has landed in DRAM at the end of the op, the kernel ends with a fence: one non-posted write per DRAM bank (the first
// NUM_DRAM_BANKS rows of the last strip, consecutive interleaved pages, rewritten with their own first word), whose
// acks cover every earlier posted write to that bank.
constexpr bool posted_out = decltype(out_args)::is_dram;
constexpr NocOptions out_opts = posted_out ? NocOptions::POSTED : NocOptions::DEFAULT;
static_assert(!posted_out || NUM_DRAM_BANKS <= tt::constants::TILE_HEIGHT, "fence must reach every DRAM bank");
uint32_t fence_page0, fence_offset, fence_bytes, fence_words[NUM_DRAM_BANKS];  // no initializers allowed

// Copy the fence words of the strip being written: row rr's first bytes at src + rr * pitch, to page page0 + rr.
inline void fence_note(uint32_t src, uint32_t pitch, uint32_t page0, uint32_t offset, uint32_t bytes) {
    invalidate_l1_cache();
    for (uint32_t rr = 0; rr < NUM_DRAM_BANKS; ++rr) {
        fence_words[rr] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + rr * pitch);
    }
    fence_page0 = page0, fence_offset = offset, fence_bytes = bytes < 4 ? bytes : 4;
}

/** Scatter one KC-wide strip into 32 output rows from page `page_row_start`, col tile k_tile_start (1
 *  async_write/row). `valid_w` = in-bounds tiles (< KC on a partial last unit); the CB always pops full KC. */
template <typename OutAcc>
inline void write_strip(
    Noc noc, const OutAcc& out_acc, uint32_t page_row_start, uint32_t k_tile_start, uint32_t valid_w) {
    CircularBuffer cb(cb_out_strip);
    cb.wait_front(k_tiles_per_unit);  // always pop the full KC strip
    if (valid_w != 0) {               // 0 when the cell is entirely past valid kv_len
        uint32_t src = cb.get_read_ptr();
        const uint32_t row_pitch = k_tiles_per_unit * frag_bytes;  // strip row stride (full KC)
        const uint32_t write_bytes = valid_w * frag_bytes;         // only in-bounds columns
        fence_note(src, row_pitch, page_row_start, k_tile_start * frag_bytes, write_bytes);
        for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
            noc.async_write<out_opts>(
                CoreLocalMem<uint32_t>(src),
                out_acc,
                write_bytes,
                {},
                {.page_id = page_row_start + rr, .offset_bytes = k_tile_start * frag_bytes});
            src += row_pitch;
        }
        noc.async_writes_flushed<out_opts>();
    }
    cb.pop_front(k_tiles_per_unit);
}

/** Row-write variant of write_strip (named arg row_write = consumed rows per key tile R > 0; selected with
 *  if constexpr, so the default program is unchanged). Writes only the rows the consumer reads:
 *  - row_lane_tiles != 0 (wide lanes form, flat cache of lanes of row_lane_tiles key tiles each): key tile t belongs to
 *    lane t / row_lane_tiles (lane u's keys are rows [u*lane_rows, (u+1)*lane_rows)); the consumer of lane u reads
 *    rows [u*R, u*R+R) (R = 1: row u; MTP lanes: R rows).
 *  - row_lane_tiles == 0 (one lane): rows [0, R).
 *  A KC > 1 unit may straddle lanes, so the strip is cut into per-lane runs of consecutive tiles; each run is one
 *  write per consumed row. Per-key values are the compute kernel's, untouched; other rows are left unwritten. The
 *  end-of-kernel fence (fence_note) still spans 32 consecutive pages, so it covers every bank whichever rows are
 *  consumed. */
template <typename OutAcc>
inline void write_strip_rows(
    Noc noc, const OutAcc& out_acc, uint32_t page_row_start, uint32_t k_tile_start, uint32_t valid_w) {
    constexpr uint32_t lane_div = row_lane_tiles != 0 ? row_lane_tiles : 1u;  // nonzero even when unused
    CircularBuffer cb(cb_out_strip);
    cb.wait_front(k_tiles_per_unit);  // always pop the full KC strip
    if (valid_w != 0) {
        const uint32_t src0 = cb.get_read_ptr();
        const uint32_t row_pitch = k_tiles_per_unit * frag_bytes;
        fence_note(src0, row_pitch, page_row_start, k_tile_start * frag_bytes, valid_w * frag_bytes);
        uint32_t c = 0;
        while (c < valid_w) {
            uint32_t lane = 0;
            uint32_t run = valid_w - c;
            if constexpr (row_lane_tiles != 0) {
                const uint32_t t = k_tile_start + c;
                lane = t / lane_div;
                const uint32_t to_lane_end = (lane + 1) * lane_div - t;
                run = run < to_lane_end ? run : to_lane_end;
            }
            for (uint32_t j = 0; j < row_write; ++j) {
                const uint32_t rr = lane * row_write + j;
                if (rr >= tt::constants::TILE_HEIGHT) {
                    break;
                }
                noc.async_write<out_opts>(
                    CoreLocalMem<uint32_t>(src0 + rr * row_pitch + c * frag_bytes),
                    out_acc,
                    run * frag_bytes,
                    {},
                    {.page_id = page_row_start + rr, .offset_bytes = (k_tile_start + c) * frag_bytes});
            }
            c += run;
        }
        noc.async_writes_flushed<out_opts>();
    }
    cb.pop_front(k_tiles_per_unit);
}

/** A unit's physical columns grouped into runs of consecutive logical k-tiles; columns past the valid length
 *  are dropped. Built once per unit and shared by the score strip and the block maxima. */
struct LogicalRuns {
    uint32_t col[k_tiles_per_unit];
    uint32_t logical[k_tiles_per_unit];
    uint32_t width[k_tiles_per_unit];
    uint32_t count = 0;

    template <typename Span>
    void build(const Span& span, uint32_t valid_w) {
        count = 0;
        for (uint32_t c = 0; c < valid_w;) {
            const uint32_t start = span.logical_tile(c);
            if (start >= span.valid_k_len_tiles) {
                ++c;
                continue;
            }
            uint32_t w = 1;
            while (c + w < valid_w) {
                const uint32_t next = span.logical_tile(c + w);
                if (next >= span.valid_k_len_tiles || next != start + w) {
                    break;
                }
                ++w;
            }
            col[count] = c;
            logical[count] = start;
            width[count] = w;
            ++count;
            c += w;
        }
    }
    void single(uint32_t start, uint32_t w) {
        col[0] = 0;
        logical[0] = start;
        width[0] = w;
        count = 1;
    }
};

/** Scatter one shard-major packed strip back to logical K columns. Consecutive physical tiles map to short
 *  logical runs; coalesce each run so a KC-sized work unit needs only a few writes per output row rather than
 *  one write per score tile. */
template <typename OutAcc>
inline void write_shard_major_strip(
    Noc noc, const OutAcc& out_acc, uint32_t page_row_start, const LogicalRuns& runs, uint32_t valid_w) {
    CircularBuffer cb(cb_out_strip);
    cb.wait_front(k_tiles_per_unit);
    if (valid_w != 0) {
        uint32_t src = cb.get_read_ptr();
        const uint32_t row_pitch = k_tiles_per_unit * frag_bytes;
        if (runs.count != 0) {
            fence_note(
                src + runs.col[0] * frag_bytes,
                row_pitch,
                page_row_start,
                runs.logical[0] * frag_bytes,
                runs.width[0] * frag_bytes);
        }
        for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
            for (uint32_t fragment = 0; fragment < runs.count; ++fragment) {
                noc.async_write<out_opts>(
                    CoreLocalMem<uint32_t>(src + runs.col[fragment] * frag_bytes),
                    out_acc,
                    runs.width[fragment] * frag_bytes,
                    {},
                    {.page_id = page_row_start + rr, .offset_bytes = runs.logical[fragment] * frag_bytes});
            }
            src += row_pitch;
        }
        noc.async_writes_flushed<out_opts>();
    }
    cb.pop_front(k_tiles_per_unit);
}

// ---- block-max-pool output (block_size>0) -----------------------------------------------------------
// Compute pushes blocks_per_unit tiles per q-tile-row, each tile's COLUMN 0 holding that block's per-query
// max. A 32x32 bf16 tile is four 16x16 faces; col 0 is in the left faces, so row R's col-0 datum is at
// (R/16)*POOL_FACE_ROW_STRIDE + (R%16)*FACE_WIDTH (uint16 elements).
constexpr uint32_t POOL_FACE_ROWS = tt::constants::TILE_HEIGHT / tt::constants::FACE_HEIGHT;
constexpr uint32_t POOL_FACE_ROW_STRIDE =
    (tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH) * tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH;
constexpr uint32_t POOL_TILE_HW = tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH;
constexpr uint16_t POOL_POS_INF_BF16 = 0x7F80;                                                  // +inf in bf16
constexpr uint32_t POOL_BLOCK_KEYS = block_pool ? block_tiles * tt::constants::TILE_WIDTH : 1;  // 1: avoid /0 codegen
// Each query row's pooled run is one NoC write from its own scratch row. A NoC write keeps each byte at its offset
// within the write-alignment word, so every scratch row must start at the same offset modulo that alignment as its
// destination (an aligned row page + col_off_bytes, a multiple of the unit width). The scratch row stride is
// therefore the full unit width, which the op keeps a multiple of the alignment (blocks_per_unit % 8 == 0,
// validate_on_program_cache_miss) -- including for a partial unit (the last k-band when kv_len is not a multiple of
// k_chunk_size), which writes only its valid blocks.
constexpr uint32_t POOL_SCRATCH_ROW_BYTES = blocks_per_unit * sizeof(uint16_t);
static_assert(
    !block_pool || POOL_SCRATCH_ROW_BYTES % NOC_L1_WRITE_ALIGNMENT_BYTES == 0,
    "indexer_score: the pooled unit width must be a multiple of the NoC write alignment");
static_assert(
    !block_pool || tt::constants::TILE_HEIGHT * POOL_SCRATCH_ROW_BYTES <= POOL_TILE_HW * sizeof(uint16_t),
    "indexer_score: pooled-output scratch rows exceed the one-tile scratch CB");

/** Gather each pooled tile's col-0 into a query-major [TILE_HEIGHT][POOL_SCRATCH_ROW_BYTES] scratch, force each
 *  query's own block to +inf (forced-local / sparse_local_block), then write each query row's run once.
 *  `q_seq_row0` = sequence-local index of this tile-row's query 0 (within Sq). */
template <typename OutAcc>
inline void write_pooled_strip(
    Noc noc,
    const OutAcc& out_acc,
    uint32_t page_row_start,
    uint32_t q_seq_row0,
    uint32_t col_off_blocks,
    uint32_t valid_blocks,
    uint32_t chunk_start_keys,
    uint32_t straddle_q_keys,
    uint32_t straddle_jump_keys) {
    CircularBuffer cb(cb_out_strip);
    cb.wait_front(blocks_per_unit);
    volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb.get_read_ptr());

    CircularBuffer scratch_cb(cb_pool_scratch);
    const uint32_t scratch_addr = scratch_cb.get_write_ptr();
    uint16_t* scratch = reinterpret_cast<uint16_t*>(scratch_addr);  // query-major, POOL_SCRATCH_ROW_BYTES per row
    constexpr uint32_t row_stride = blocks_per_unit;

    for (uint32_t b = 0; b < valid_blocks; ++b) {
        volatile tt_l1_ptr uint16_t* tile = src + b * POOL_TILE_HW;
        uint32_t qrow = 0;
        for (uint32_t fr = 0; fr < POOL_FACE_ROWS; ++fr) {
            const uint32_t face_base = fr * POOL_FACE_ROW_STRIDE;
            for (uint32_t rr = 0; rr < tt::constants::FACE_HEIGHT; ++rr) {
                scratch[qrow * row_stride + b] = tile[face_base + rr * tt::constants::FACE_WIDTH];  // col 0, row qrow
                ++qrow;
            }
        }
    }

    // Forced-local block (sparse_local_block=1): force each query's own block to +inf so top-k always
    // keeps it. Query (q_seq_row0 + rr)'s block = q_pos / POOL_BLOCK_KEYS, where q_pos is the diagonal key
    // position -- causal_diag_tile evaluated in KEYS (all args key units; the straddle jump is applied for
    // the mid-slab boundary chip, 0 otherwise so the common case is unchanged). Stamp only when it lands in
    // this unit's [col_off_blocks, +valid).
    for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
        const uint32_t q_seq = q_seq_row0 + rr;
        const uint32_t q_pos = iscore::causal_diag_tile(q_seq, chunk_start_keys, straddle_q_keys, straddle_jump_keys);
        const uint32_t local_block = q_pos / POOL_BLOCK_KEYS;
        if (local_block >= col_off_blocks && local_block < col_off_blocks + valid_blocks) {
            scratch[rr * row_stride + (local_block - col_off_blocks)] = POOL_POS_INF_BF16;
        }
    }

    const uint32_t row_bytes = valid_blocks * sizeof(uint16_t);
    const uint32_t col_off_bytes = col_off_blocks * sizeof(uint16_t);
    fence_note(scratch_addr, POOL_SCRATCH_ROW_BYTES, page_row_start, col_off_bytes, row_bytes);
    for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
        noc.async_write<out_opts>(
            CoreLocalMem<uint32_t>(scratch_addr + rr * POOL_SCRATCH_ROW_BYTES),
            out_acc,
            row_bytes,
            {},
            {.page_id = page_row_start + rr, .offset_bytes = col_off_bytes});
    }
    noc.async_writes_flushed<out_opts>();  // sent before scratch / the CB page is reused
    cb.pop_front(blocks_per_unit);
}

// ---- block maxima output (block_max_out) --------------------------------------------------------------------
// Compute pushes each q-row's block_max_pooled_tiles(KC) tiles, k-tile c's maximum of row R at datum
// block_max_datum(c, R). Maxima page = one score row, ceil(T/32) bf16 entries, so k-tile
// t's maximum is entry t. A NoC write keeps each byte at its offset within the 16-byte write-alignment word: each
// row's run is staged at its destination's offset in that word, in a scratch row of block_max_row_bytes (the host's
// pitch, for which it sizes the scratch CB): whole words, room for a run and its lead.
static_assert(
    !block_max_out || (block_max_row_bytes % NOC_DRAM_WRITE_ALIGNMENT_BYTES == 0 &&
                       block_max_row_bytes >= k_tiles_per_unit * sizeof(uint16_t) + NOC_DRAM_WRITE_ALIGNMENT_BYTES - 2),
    "indexer_score: block maxima scratch pitch");

// Waits for this RISC's stores to L1, the last of them to the word at `addr`, to land before the NoC reads them: the
// fence drains the store queue, L1 serves the load after the stores, and using the loaded value waits for the load.
inline __attribute__((always_inline)) void wait_l1_store(uint32_t addr) {
    asm volatile("fence" ::: "memory");
    uint32_t value = *reinterpret_cast<const volatile uint32_t*>(addr & ~3u);
    asm volatile("mv %0, %0" : "+r"(value) : : "memory");
}

// The lanes of a q-group row (all cores with the same row_group) send their maxima to the row's slice cores over the
// NoC; slice core l holds entries [l * slice_entries, (l + 1) * slice_entries) of each query row the row produces
// (block_max_slice_entries), local row ((phase % slice phases) * q_tiles_per_unit + q_row) * TILE_HEIGHT + r. Once
// every lane has signalled a phase's sends landed, the slice core writes each of its query rows' slice to DRAM in one
// write.
template <uint32_t lanes>
struct MaximaSlices {
    static constexpr uint32_t entries = indexer_ring_schedule::block_max_slice_entries(k_len_tiles, lanes);
    static constexpr uint32_t row_bytes = entries * sizeof(uint16_t);
    uint32_t base;  // the slice CB, at the same address on every core
    uint32_t x[lanes], y[lanes];
};

/** Send one q-row's block maxima to the slice cores: run i is the strip's tiles from runs.col[i], whose maxima are
 *  entries from runs.logical[i], runs.width[i] of them. A run crossing a slice boundary is sent in two pieces. */
template <uint32_t lanes>
inline void send_block_maxima(
    Noc noc, const MaximaSlices<lanes>& slices, uint32_t slice_row0, const LogicalRuns& runs) {
    using Slices = MaximaSlices<lanes>;
    constexpr uint32_t pooled_tiles = indexer_ring_schedule::block_max_pooled_tiles(k_tiles_per_unit);
    CircularBuffer cb(cb_block_max);
    cb.wait_front(pooled_tiles);
    const auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb.get_read_ptr());
    const uint32_t scratch_addr = CircularBuffer(cb_pool_scratch).get_write_ptr();
    for (uint32_t run = 0; run < runs.count; ++run) {
        const uint32_t lead = runs.logical[run] * sizeof(uint16_t) % NOC_L1_WRITE_ALIGNMENT_BYTES;
        for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
            auto* row = reinterpret_cast<uint16_t*>(scratch_addr + rr * block_max_row_bytes + lead);
            for (uint32_t i = 0; i < runs.width[run]; ++i) {
                row[i] = src[indexer_ring_schedule::block_max_datum(runs.col[run] + i, rr)];
            }
        }
        wait_l1_store(
            scratch_addr + (tt::constants::TILE_HEIGHT - 1) * block_max_row_bytes + lead +
            (runs.width[run] - 1) * sizeof(uint16_t));
        for (uint32_t done = 0; done < runs.width[run];) {
            const uint32_t entry = runs.logical[run] + done;
            const uint32_t lane = entry / Slices::entries;
            const uint32_t width = std::min(runs.width[run] - done, (lane + 1) * Slices::entries - entry);
            const uint32_t dst =
                slices.base + slice_row0 * Slices::row_bytes + (entry - lane * Slices::entries) * sizeof(uint16_t);
            const uint32_t piece = scratch_addr + lead + done * sizeof(uint16_t);
            for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(piece + rr * block_max_row_bytes),
                    UnicastEndpoint{},
                    width * sizeof(uint16_t),
                    {},
                    {.noc_x = slices.x[lane], .noc_y = slices.y[lane], .addr = dst + rr * Slices::row_bytes});
            }
            done += width;
        }
        // Sent before the scratch is restaged or the CB pages are released.
        noc.async_writes_flushed();
    }
    cb.pop_front(pooled_tiles);
}

void kernel_main() {
    fence_bytes = 0;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(indexer_common::writer::Output);
    const auto schedule = core_schedule();
    const uint32_t row_group0 = schedule.row_group;
    const uint32_t band0 = schedule.band_start;
    const uint32_t num_bands = schedule.band_count;
    // The common valid length caps columns written per cell (full when unset).
    uint32_t kv_len_tiles = get_common_arg_val<uint32_t>(indexer_common::writer::KvLength);
    // Per-device chunk-start (tiles); runtime so distinct values reuse one program. Only the block-pool
    // forced-local stamp uses it; always set.
    // Mid-slab boundary-chip forced-local block jump (tiles); both 0 off the boundary chip.
    uint32_t chunk_start_tiles = get_common_arg_val<uint32_t>(indexer_common::writer::ChunkStart);
    uint32_t straddle_q_tiles = get_common_arg_val<uint32_t>(indexer_common::writer::StraddleQ);
    uint32_t straddle_jump_tiles_rt = get_common_arg_val<uint32_t>(indexer_common::writer::StraddleJump);
    const uint32_t block_max_from_tiles = get_common_arg_val<uint32_t>(indexer_common::writer::BlockMaxFrom);
    if constexpr (chunk_start_from_metadata) {
        // Take the reader's derivation, do not re-derive: kv_len_tiles decides how many output columns this
        // kernel drains, and compute produced its strips against the reader's value. One derivation, two
        // mailboxes, so the two cannot disagree.
        //
        // ALL FOUR, not just kv_len. The other three feed causal_diag_tile below, and on the metadata path
        // their runtime args are baked from args.chunk_start_idx -- which is unset there, so they stay at
        // the chunk-0 values for every chunk. Compute already reads all four from its own mailbox; the
        // writer reading only one made its causal diagonal disagree with compute's from chunk 1 onward.
        // Invisible on the SP-only path (tp_index == 0 and Sq == chunk_local, so nothing straddles and the
        // stale values happen to be right); it shows up as KV PCC degrading with chunk count under
        // tp_shard_kv.
        CircularBuffer wmeta(cb_meta_writer);
        wmeta.wait_front(1);
        invalidate_l1_cache();
        const auto bounds = CoreLocalMem<volatile IndexerScoreMetadataBounds>(wmeta.get_read_ptr());
        kv_len_tiles = bounds->kv_len_tiles;
        if constexpr (metadata_kind == indexer_metadata_kind::ChunkStart) {
            chunk_start_tiles = bounds->chunk_start_tiles;
            straddle_q_tiles = bounds->straddle_q_tile;
            straddle_jump_tiles_rt = bounds->straddle_jump_tiles;
        }
        wmeta.pop_front(1);
    }
    const uint32_t chunk_start_keys = chunk_start_tiles * tt::constants::TILE_WIDTH;
    const uint32_t straddle_q_keys = straddle_q_tiles * tt::constants::TILE_WIDTH;
    const uint32_t straddle_jump_keys = straddle_jump_tiles_rt * tt::constants::TILE_WIDTH;

    const auto out_acc = TensorAccessor(out_args, out_addr, page_bytes);
    // The maxima tensor's accessor follows the output's (which stands in for it without block maxima).
    constexpr auto max_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t max_arg0 = indexer_common::writer::Count + shard_physical_sp;
    const auto max_acc = TensorAccessor(
        max_args, block_max_out ? get_common_arg_val<uint32_t>(max_arg0) : 0, k_len_tiles * sizeof(uint16_t));
    constexpr NocOptions max_opts = decltype(max_args)::is_dram ? NocOptions::POSTED : NocOptions::DEFAULT;
    // Block maxima are produced only from block_max_from_tiles (see block_max_from_length).
    const bool write_maxima = block_max_out && kv_len_tiles >= block_max_from_tiles;
    constexpr uint32_t lanes = schedule_blocks * schedule_cols;
    constexpr uint32_t slice_phases = indexer_ring_schedule::block_max_slice_phases(group_phases);
    constexpr uint32_t phase_rows = q_tiles_per_unit * tt::constants::TILE_HEIGHT;
    using Slices = MaximaSlices<lanes>;
    Slices slices;
    // After the maxima buffer: the landed and the freed semaphore of each slice slot (phase % slice_phases), then the
    // physical x of each column and y of each row. Per slot, so a count only ever covers the slot's current phase.
    const auto slice_semaphore = [](uint32_t arg) {
        return Semaphore<>(block_max_out ? get_common_arg_val<uint32_t>(arg) : 0);
    };
    Semaphore<> landed[2] = {slice_semaphore(max_arg0 + 1), slice_semaphore(max_arg0 + 2)};
    Semaphore<> freed[2] = {slice_semaphore(max_arg0 + 3), slice_semaphore(max_arg0 + 4)};
    // This core's slice: entries [slice_first, slice_end) below the valid length.
    const uint32_t slice_first = schedule.band_start * Slices::entries;
    const uint32_t slice_end = std::min(slice_first + Slices::entries, std::min(kv_len_tiles, k_len_tiles));
    if constexpr (block_max_out) {
        constexpr uint32_t xs = max_arg0 + 5, ys = xs + schedule_cols;
        slices.base = CircularBuffer(cb_max_slice).get_write_ptr();
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const uint32_t block = lane % schedule_blocks;  // lane = block + col * blocks (indexer_schedule)
            slices.x[lane] = get_common_arg_val<uint32_t>(xs + lane / schedule_blocks);
            slices.y[lane] = get_common_arg_val<uint32_t>(ys + block * group_stride + row_group0);
        }
    }

    Noc noc;

    WorkUnitSpan span;
    span.set_valid_k_len_tiles(kv_len_tiles);
    [[maybe_unused]] uint32_t idx_bounds[len_bounds_cap] = {};
    if constexpr (len_enabled) {
        // Per-lane live-tile bounds from the reader's mailbox: the same skip rule as reader and compute.
        CircularBuffer cb_len(cb_len_writer);
        cb_len.wait_front(1);
        invalidate_l1_cache();
        const auto words = CoreLocalMem<volatile uint32_t>(cb_len.get_read_ptr());
        for (uint32_t i = 0; i < len_lanes; ++i) {
            idx_bounds[i] = words[i];
        }
        cb_len.pop_front(1);
        span.lane_bounds = idx_bounds;
    }
    ShardMajorWorkUnitSpan<shard_block_cyclic, shard_chunk_local, shard_key_stripes, shard_physical_sp> shard_span;
    shard_span.set_valid_k_len_tiles(kv_len_tiles);

    // Output [B, num_out_groups, Sq, T]: plane g occupies rows [g*Sq, (g+1)*Sq). Compute pushes
    // num_out_groups * QC strips per cell in g-major order; drain them the same way.
    constexpr uint32_t sq_rows = q_len_tiles * tt::constants::TILE_HEIGHT;  // rows per plane (Sq)

    // Slice core: once every lane's sends of `phase` have landed, write the phase's rows of this core's slice, then
    // free them for the phase that reuses them.
    auto write_slice = [&](uint32_t phase) {
        landed[phase % slice_phases].wait_min(lanes * (phase / slice_phases + 1));
        if (slice_first < slice_end) {
            const uint32_t group = row_group0 + phase * group_stride;
            const uint32_t src = slices.base + (phase % slice_phases) * phase_rows * Slices::row_bytes;
            for (uint32_t row = 0; row < phase_rows; ++row) {
                noc.async_write<max_opts>(
                    CoreLocalMem<uint32_t>(src + row * Slices::row_bytes),
                    max_acc,
                    (slice_end - slice_first) * sizeof(uint16_t),
                    {},
                    {.page_id = group * phase_rows + row, .offset_bytes = slice_first * sizeof(uint16_t)});
            }
            noc.async_writes_flushed<max_opts>();
        }
        if (phase + slice_phases < group_phases) {
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                freed[phase % slice_phases].up(noc, slices.x[lane], slices.y[lane], 1);
            }
        }
    };

    for (uint32_t phase = 0; phase < group_phases; ++phase) {
        if constexpr (block_max_out) {
            // This phase reuses the slice rows of phase - slice_phases: wait until every slice core wrote them out.
            if (write_maxima && phase >= slice_phases) {
                freed[phase % slice_phases].wait_min(lanes * (phase / slice_phases));
            }
        }
        auto ring_schedule = indexer_ring_schedule::
            for_lane<shard_physical_sp, k_len_tiles, k_tiles_per_unit, schedule_blocks, schedule_cols>(band0);
        const uint32_t group = row_group0 + phase * group_stride;
        for (uint32_t band_i = 0; band_i < num_bands; ++band_i) {
            uint32_t band = band_i;
            uint32_t k_tile0 = 0;
            uint32_t valid_w = 0;
            if constexpr (fused_ring_enabled) {
                uint32_t physical_start = 0;
                ring_schedule.next(
                    [](uint32_t shard) { return get_common_arg_val<uint32_t>(indexer_common::writer::Count + shard); },
                    physical_start);
                shard_span.set(group, physical_start, k_len_tiles / shard_physical_sp);
                k_tile0 = physical_start;
                valid_w = shard_span.k_tiles();
            } else {
                span.set(group, band0 + band);
                k_tile0 = span.k_tile_start();
                valid_w = span.k_tiles();
            }
            // The reader/compute do no K/output work for cells wholly past the runtime prefix.
            // Their q-mcast bookkeeping is completed independently before this point.
            if (valid_w == 0) {
                continue;
            }
            // block-pool: this band's slice starts at block-column k_tile0/block_tiles, width valid_blocks.
            const uint32_t col_off_blocks = block_pool ? (k_tile0 / block_tiles) : 0;
            const uint32_t valid_blocks = block_pool ? (valid_w / block_tiles) : 0;  // == blocks_per_unit (no partial)
            // The unit's runs of consecutive logical k-tiles (one plane when block_max_out).
            LogicalRuns runs;
            if constexpr (fused_ring_enabled && shard_block_cyclic) {
                runs.build(shard_span, valid_w);
            } else {
                runs.single(k_tile0, valid_w);
            }
            if constexpr (block_max_out) {
                if (write_maxima) {
                    for (uint32_t q_row = 0; q_row < q_tiles_per_unit; ++q_row) {
                        send_block_maxima(
                            noc,
                            slices,
                            ((phase % slice_phases) * q_tiles_per_unit + q_row) * tt::constants::TILE_HEIGHT,
                            runs);
                    }
                }
            }
            for (uint32_t g = 0; g < num_out_groups; ++g) {
                const uint32_t plane_row0 = g * sq_rows;
                for (uint32_t q_row = 0; q_row < q_tiles_per_unit; ++q_row) {
                    const uint32_t q_seq_row0 =
                        (group * q_tiles_per_unit + q_row) * tt::constants::TILE_HEIGHT;  // within Sq
                    const uint32_t page_row_start = plane_row0 + q_seq_row0;
                    if constexpr (block_pool) {
                        write_pooled_strip(
                            noc,
                            out_acc,
                            page_row_start,
                            q_seq_row0,
                            col_off_blocks,
                            valid_blocks,
                            chunk_start_keys,
                            straddle_q_keys,
                            straddle_jump_keys);
                    } else {
                        if constexpr (fused_ring_enabled && shard_block_cyclic) {
                            write_shard_major_strip(noc, out_acc, page_row_start, runs, valid_w);
                        } else {
                            if constexpr (row_write != 0) {
                                write_strip_rows(noc, out_acc, page_row_start, k_tile0, valid_w);
                            } else {
                                write_strip(noc, out_acc, page_row_start, k_tile0, valid_w);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (block_max_out) {
            if (write_maxima) {
                // Signal every slice core once this phase's sends have landed, then write out the slice rows of the
                // phase slice_phases - 1 back. With two phases' rows, a lane's phase p sends wait only for phase p - 2
                // to be written out, so the row's lanes keep in step per phase only in the writer.
                noc.async_write_barrier();
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    landed[phase % slice_phases].up(noc, slices.x[lane], slices.y[lane], 1);
                }
                if (phase + 1 >= slice_phases) {
                    write_slice(phase + 1 - slice_phases);
                }
            }
        }
    }
    if constexpr (block_max_out) {
        if (write_maxima) {
            for (uint32_t phase = group_phases + 1 - slice_phases; phase < group_phases; ++phase) {
                write_slice(phase);
            }
            // Posted writes return no acks: as for the scores (see posted_out), one non-posted write per DRAM bank
            // after them -- the first rows of the last phase, rewritten from the slice -- covers them.
            if (max_opts == NocOptions::POSTED && slice_first < slice_end) {
                const uint32_t src = slices.base + ((group_phases - 1) % slice_phases) * phase_rows * Slices::row_bytes;
                const uint32_t page0 = (row_group0 + (group_phases - 1) * group_stride) * phase_rows;
                for (uint32_t rr = 0; rr < NUM_DRAM_BANKS; ++rr) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(src + rr * Slices::row_bytes),
                        max_acc,
                        std::min<uint32_t>(
                            (slice_end - slice_first) * sizeof(uint16_t), NOC_DRAM_WRITE_ALIGNMENT_BYTES),
                        {},
                        {.page_id = page0 + rr, .offset_bytes = slice_first * sizeof(uint16_t)});
                }
            }
            // Every lane's ups have arrived (each count reached its final value above); reset for the next run. This
            // core's own ups are acknowledged before it exits.
            noc.async_atomic_barrier();
            for (uint32_t slot = 0; slot < slice_phases; ++slot) {
                landed[slot].set(0);
                freed[slot].set(0);
            }
        }
    }
    // The fence (see posted_out). Its words are staged in cb_out_strip, which is free once the last strip is drained.
    if (posted_out && fence_bytes != 0) {
        const uint32_t stage = CircularBuffer(cb_out_strip).get_read_ptr();
        for (uint32_t rr = 0; rr < NUM_DRAM_BANKS; ++rr) {
            const uint32_t word = stage + rr * NOC_L1_WRITE_ALIGNMENT_BYTES;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word) = fence_words[rr];
            noc.async_write(
                CoreLocalMem<uint32_t>(word),
                out_acc,
                fence_bytes,
                {},
                {.page_id = fence_page0 + rr, .offset_bytes = fence_offset});
        }
    }
    noc.async_write_barrier();
}
