// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for indexer_score: drains compute's output and scatters it row-major (page = row; future keys
// pre-stamped -inf). Loops num_out_groups planes (page offset g*Sq). block_size==0: scatter each untilized
// KC strip's 32 rows. block_size>0: extract per-query block maxes from the pooled tiles' col 0, force each
// query's own block to +inf, scatter (forced-local block / sparse_local_block).

#include "indexer_score_runtime_args.hpp"
#include "indexer_schedule.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tile_constants.h"

#include "indexer_score_common.hpp"  // shared CB indices, compile-time dims, work-unit walk
#include "indexer_score_zones.hpp"   // diagnostic phase timers (IZ.1; off unless INDEXER_SCORE_ZONES)
#include "indexer_score_metadata.hpp"
#include "indexer_score_ranges.hpp"  // bring-up fork (PB.7C): per-device query-row ranges

constexpr bool fused_ring_enabled = get_compile_time_arg_val(num_common_ct_args) != 0;
constexpr uint32_t page_bytes = get_compile_time_arg_val(num_common_ct_args + 1);  // row-major page = T*2 bytes
constexpr bool shard_block_cyclic = get_compile_time_arg_val(num_common_ct_args + 2) != 0;
constexpr uint32_t shard_chunk_local = get_compile_time_arg_val(num_common_ct_args + 3);
constexpr uint32_t shard_key_stripes = get_compile_time_arg_val(num_common_ct_args + 4);
constexpr uint32_t shard_physical_sp = get_compile_time_arg_val(num_common_ct_args + 5);
// Trace-safe metadata flag, appended after out's accessor args by both factories (0 on the classic path).
// The writer needs nothing else: kv_len is pinned to the compile-time full width on that path.
// out's accessor sits after the shard block; #55617 inserted shard_key_stripes there, so the probe
// moves from +5 to +6. It must track that block's width or the metadata flag reads an accessor word.
constexpr auto writer_out_args_probe = TensorAccessorArgs<num_common_ct_args + 6>();
constexpr uint32_t metadata_args_base = writer_out_args_probe.next_compile_time_args_offset();
constexpr bool chunk_start_from_metadata = get_compile_time_arg_val(metadata_args_base) != 0;
constexpr uint32_t cb_meta_writer = get_compile_time_arg_val(metadata_args_base + 1);

constexpr uint32_t frag_bytes = tt::constants::TILE_WIDTH * sizeof(uint16_t);  // one bf16 tile row

// Non-posted writes can hang the chip under other DRAM traffic, so writes to DRAM are posted, and write barriers are
// replaced by waiting for the posted writes to be flushed. Posted writes return no acks, so to make sure the output
// has landed in DRAM at the end of the op, the kernel ends with a fence: one non-posted write per DRAM bank (the first
// NUM_DRAM_BANKS rows of the last strip, consecutive interleaved pages, rewritten with their own first word), whose
// acks cover every earlier posted write to that bank.
constexpr bool posted_out = decltype(writer_out_args_probe)::is_dram;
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

#ifdef INDEXER_SCORE_BLOCK_EPILOGUE
// ---- bring-up fork: block epilogue (opt-in; the define is absent in the default program) ---------------------
// Blocks of ep_block_keys adjacent LOGICAL keys (block b = keys [b bk, (b + 1) bk), 32 / bk blocks per score tile).
// block_bias [Sq, NB] bf16 TILE: a block whose bias is nonzero (-inf) has its scores written -inf (0 keeps them); a
// strip (32 query rows) reads the bias tile(s) of its row block, one 2 KB read each, cached while the next strip
// needs the same tile. block_max_out [Sq, NBm] fp32 ROW_MAJOR: the max of each block's (biased) bf16 scores,
// widened exactly to fp32; ep_pin stamps +inf on each query's own block (the block of its newest visible key). Both
// work on the untilized strip in L1 before its rows go out, per fragment of consecutive logical tiles.
constexpr uint32_t ep_base =
    TensorAccessorArgs<metadata_args_base + 2>().next_compile_time_args_offset();  // after main's maxima accessor
constexpr uint32_t ep_block_keys = get_compile_time_arg_val(ep_base);
constexpr bool ep_bias = get_compile_time_arg_val(ep_base + 1) != 0;
constexpr bool ep_max = get_compile_time_arg_val(ep_base + 2) != 0;
constexpr bool ep_pin = get_compile_time_arg_val(ep_base + 3) != 0;
constexpr uint32_t cb_ep_bias = get_compile_time_arg_val(ep_base + 4);
constexpr uint32_t cb_ep_max = get_compile_time_arg_val(ep_base + 5);
constexpr uint32_t ep_bias_row_tiles = get_compile_time_arg_val(ep_base + 6);  // NB / 32 bias tiles per row block
constexpr uint32_t ep_max_page_bytes = get_compile_time_arg_val(ep_base + 7);
constexpr auto ep_bias_args = TensorAccessorArgs<ep_base + 8>();
constexpr auto ep_max_args = TensorAccessorArgs<ep_bias_args.next_compile_time_args_offset()>();
static_assert(ep_block_keys > 0 && tt::constants::TILE_WIDTH % ep_block_keys == 0, "block_keys must divide 32");
constexpr uint32_t ep_blocks_per_tile = tt::constants::TILE_WIDTH / ep_block_keys;
constexpr uint32_t ep_max_tile_bytes = ep_blocks_per_tile * sizeof(uint32_t);  // a tile's max run (fp32)
static_assert(!ep_max || ep_max_tile_bytes % NOC_DRAM_WRITE_ALIGNMENT_BYTES == 0, "block max run not write-aligned");
constexpr uint32_t ep_bias_tile_bytes = tt::constants::TILE_HW * sizeof(uint16_t);  // one bf16 bias tile
// Bias tiles a strip can touch: per fragment its blocks' tile span (+1 for a straddle), KC fragments at most.
constexpr uint32_t ep_bias_slots =
    k_tiles_per_unit *
    ((k_tiles_per_unit * ep_blocks_per_tile + tt::constants::TILE_WIDTH - 1) / tt::constants::TILE_WIDTH + 1);
uint32_t ep_bias_tag[ep_bias_slots];  // the bias tile id each scratch slot holds (0xFFFFFFFF: none)
constexpr uint16_t EP_NEG_INF_BF16 = 0xFF80;
constexpr uint32_t EP_POS_INF_FP32 = 0x7F800000u;
#define EP_PARAM , const EpCtx &ep, uint32_t q_seq_row0
#define EP_ARG , ep, q_seq_row0

struct EpFragments {
    uint32_t col[k_tiles_per_unit];      // first physical strip column
    uint32_t logical[k_tiles_per_unit];  // its logical K tile
    uint32_t width[k_tiles_per_unit];    // consecutive tiles
    uint32_t n = 0;
};

/** Block epilogue of one strip (32 query rows from Sq row q_seq_row0; logical tiles per fragment). Issues the bias
 *  reads before waiting for compute's strip (overlap), applies the bias, then writes the block maxes (async,
 *  non-posted: the next strip's epilogue flushes them before reusing the scratch, the kernel's last barrier acks
 *  them). Leaves the strip waited (front). */
struct EpCtx {
    decltype(TensorAccessor(ep_bias_args, 0, ep_bias_tile_bytes)) bias_acc;
    decltype(TensorAccessor(ep_max_args, 0, ep_max_page_bytes)) max_acc;
    uint32_t chunk_start_keys;
    uint32_t straddle_q_keys;
    uint32_t straddle_jump_keys;
};

/** A bf16 tile's element (r, c) (four 16x16 faces, row-major within a face). */
inline uint32_t ep_tile_offset(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * (tt::constants::FACE_HEIGHT * tt::constants::FACE_WIDTH) + (r & 15) * 16 +
           (c & 15);
}

inline void block_epilogue(Noc noc, CircularBuffer& cb, const EpCtx& ep, const EpFragments& fr, uint32_t q_seq_row0) {
    const auto& bias_acc = ep.bias_acc;
    const auto& max_acc = ep.max_acc;
    uint32_t bias_base = 0;
    uint32_t slot0[k_tiles_per_unit];  // per fragment: its first bias slot
    uint32_t bt0[k_tiles_per_unit];    // per fragment: its first bias tile column
    if constexpr (ep_bias) {
        bias_base = CircularBuffer(cb_ep_bias).get_write_ptr();
        const uint32_t row_tile = q_seq_row0 / tt::constants::TILE_HEIGHT;
        uint32_t slot = 0;
        for (uint32_t f = 0; f < fr.n; ++f) {
            const uint32_t b0 = fr.logical[f] * ep_blocks_per_tile;
            const uint32_t b1 = (fr.logical[f] + fr.width[f]) * ep_blocks_per_tile;  // exclusive
            bt0[f] = b0 / tt::constants::TILE_WIDTH;
            slot0[f] = slot;
            for (uint32_t bt = bt0[f]; bt <= (b1 - 1) / tt::constants::TILE_WIDTH; ++bt, ++slot) {
                const uint32_t page = row_tile * ep_bias_row_tiles + bt;
                if (ep_bias_tag[slot] != page) {  // the previous strip read another tile into this slot
                    noc.async_read(
                        bias_acc,
                        CoreLocalMem<uint32_t>(bias_base + slot * ep_bias_tile_bytes),
                        ep_bias_tile_bytes,
                        {.page_id = page},
                        {});
                    ep_bias_tag[slot] = page;
                }
            }
        }
    }
    cb.wait_front(k_tiles_per_unit);
    const uint32_t strip = cb.get_read_ptr();
    const uint32_t row_pitch = k_tiles_per_unit * frag_bytes;
    if constexpr (ep_bias) {
        noc.async_read_barrier();
        for (uint32_t f = 0; f < fr.n; ++f) {
            for (uint32_t t = 0; t < fr.width[f]; ++t) {
                const uint32_t b = (fr.logical[f] + t) * ep_blocks_per_tile;  // the tile's first block
                const uint32_t col = b % tt::constants::TILE_WIDTH;           // within its bias tile
                const uint16_t* bias = reinterpret_cast<const uint16_t*>(
                    bias_base + (slot0[f] + b / tt::constants::TILE_WIDTH - bt0[f]) * ep_bias_tile_bytes);
                for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
                    uint16_t* vals = reinterpret_cast<uint16_t*>(strip + rr * row_pitch + (fr.col[f] + t) * frag_bytes);
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < ep_blocks_per_tile; ++j) {
                        if ((bias[ep_tile_offset(rr, col + j)] & 0x7FFFu) != 0) {
                            if constexpr (ep_block_keys % 2 == 0) {  // word stores of two -inf
                                uint32_t* w = reinterpret_cast<uint32_t*>(vals + j * ep_block_keys);
#pragma GCC unroll 16
                                for (uint32_t e = 0; e < ep_block_keys / 2; ++e) {
                                    w[e] = (uint32_t(EP_NEG_INF_BF16) << 16) | EP_NEG_INF_BF16;
                                }
                            } else {
                                vals[j] = EP_NEG_INF_BF16;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (ep_max) {
        const uint32_t max_base = CircularBuffer(cb_ep_max).get_write_ptr();
        constexpr uint32_t max_row = k_tiles_per_unit * ep_max_tile_bytes;
        noc.async_writes_flushed();  // the previous strip's max writes left the scratch (the score flush is posted)
        for (uint32_t rr = 0; rr < tt::constants::TILE_HEIGHT; ++rr) {
            uint32_t pin_block = 0xFFFFFFFFu;
            if constexpr (ep_pin) {
                // the query's newest visible key (compressed units) -> its block
                const uint32_t q_pos = iscore::causal_diag_tile(
                    q_seq_row0 + rr, ep.chunk_start_keys, ep.straddle_q_keys, ep.straddle_jump_keys);
                const uint32_t visible = (q_pos + 1) / key_compression_ratio;
                pin_block = visible ? (visible - 1) / ep_block_keys : 0xFFFFFFFFu;
            }
            uint32_t* out = reinterpret_cast<uint32_t*>(max_base + rr * max_row);
            for (uint32_t f = 0; f < fr.n; ++f) {
                for (uint32_t t = 0; t < fr.width[f]; ++t) {
                    // 32-bit loads: two bf16 per word, each widened to fp32 bits in place (<< 16 / the high half)
                    const uint32_t* words =
                        reinterpret_cast<const uint32_t*>(strip + rr * row_pitch + (fr.col[f] + t) * frag_bytes);
                    uint32_t* o = out + (fr.col[f] + t) * ep_blocks_per_tile;
                    const uint32_t block0 = (fr.logical[f] + t) * ep_blocks_per_tile;
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < ep_blocks_per_tile; ++j) {
                        uint32_t best;
                        if constexpr (ep_block_keys == 1) {
                            const uint32_t w = words[j / 2];
                            best = (j & 1) ? (w & 0xFFFF0000u) : (w << 16);
                        } else {
                            // fp32 bits as int32: the largest float is the signed max when it is >= 0, else (every
                            // value negative: magnitudes order the other way) the signed min (Zbb max / min)
                            const uint32_t* bw = words + j * (ep_block_keys / 2);
                            int32_t mx = static_cast<int32_t>(bw[0] << 16), mn = mx;
#pragma GCC unroll 16
                            for (uint32_t e = 0; e < ep_block_keys / 2; ++e) {
                                const uint32_t w = bw[e];
                                const int32_t lo = static_cast<int32_t>(w << 16);
                                const int32_t hi = static_cast<int32_t>(w & 0xFFFF0000u);
                                mx = mx > lo ? mx : lo;
                                mx = mx > hi ? mx : hi;
                                mn = mn < lo ? mn : lo;
                                mn = mn < hi ? mn : hi;
                            }
                            best = static_cast<uint32_t>(mx >= 0 ? mx : mn);
                        }
                        o[j] = (block0 + j == pin_block) ? EP_POS_INF_FP32 : best;
                    }
                }
            }
            for (uint32_t f = 0; f < fr.n; ++f) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(max_base + rr * max_row + fr.col[f] * ep_max_tile_bytes),
                    max_acc,
                    fr.width[f] * ep_max_tile_bytes,
                    {},
                    {.page_id = q_seq_row0 + rr, .offset_bytes = fr.logical[f] * ep_max_tile_bytes});
            }
        }
    }
}
#else
#define EP_PARAM
#define EP_ARG
#endif

/** Scatter one KC-wide strip into 32 output rows from page `page_row_start`, col tile k_tile_start (1
 *  async_write/row). `valid_w` = in-bounds tiles (< KC on a partial last unit); the CB always pops full KC. */
template <typename OutAcc>
inline void write_strip(
    Noc noc, const OutAcc& out_acc, uint32_t page_row_start, uint32_t k_tile_start, uint32_t valid_w EP_PARAM) {
    CircularBuffer cb(cb_out_strip);
#ifdef INDEXER_SCORE_BLOCK_EPILOGUE
    if (valid_w != 0) {  // bring-up fork: one fragment (this path's logical tiles are contiguous)
        EpFragments fr;
        fr.col[0] = 0;
        fr.logical[0] = k_tile_start;
        fr.width[0] = valid_w;
        fr.n = 1;
        block_epilogue(noc, cb, ep, fr, q_seq_row0);  // waits for the strip
    } else {
        cb.wait_front(k_tiles_per_unit);
    }
#else
    cb.wait_front(k_tiles_per_unit);  // always pop the full KC strip
#endif
    if (valid_w != 0) {  // 0 when the cell is entirely past valid kv_len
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
    Noc noc, const OutAcc& out_acc, uint32_t page_row_start, const LogicalRuns& runs, uint32_t valid_w EP_PARAM) {
    IZ_SCOPE(WStrip);
    CircularBuffer cb(cb_out_strip);
#ifndef INDEXER_SCORE_BLOCK_EPILOGUE
    cb.wait_front(k_tiles_per_unit);
#endif
    if (valid_w != 0) {
#ifdef INDEXER_SCORE_BLOCK_EPILOGUE
        {  // bring-up fork: bias / block max on the strip (main's logical runs), waits for it
            EpFragments fr;
            for (uint32_t f = 0; f < runs.count; ++f) {
                fr.col[f] = runs.col[f];
                fr.logical[f] = runs.logical[f];
                fr.width[f] = runs.width[f];
            }
            fr.n = runs.count;
            block_epilogue(noc, cb, ep, fr, q_seq_row0);
        }
#endif
        uint32_t src = cb.get_read_ptr();
        const uint32_t row_pitch = k_tiles_per_unit * frag_bytes;
        IZ_SCOPE(WWrite);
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
#ifdef INDEXER_SCORE_BLOCK_EPILOGUE
    else {
        cb.wait_front(k_tiles_per_unit);
    }
#endif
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
// t's maximum is entry t. The lanes send them to the slice cores entry-major (below), staged in the scratch
// (block_max_scratch_bytes, the host's size for it: the sender's staged runs and the slice core's row stages).

// Waits for this RISC's stores to L1, the last of them to the word at `addr`, to land before the NoC reads them: the
// fence drains the store queue, L1 serves the load after the stores, and using the loaded value waits for the load.
inline __attribute__((always_inline)) void wait_l1_store(uint32_t addr) {
    asm volatile("fence" ::: "memory");
    uint32_t value = *reinterpret_cast<const volatile uint32_t*>(addr & ~3u);
    asm volatile("mv %0, %0" : "+r"(value) : : "memory");
}

// The lanes of a q-group row (all cores with the same row_group) send their maxima to the row's slice cores over the
// NoC; slice core l holds entries [l * slice_entries, (l + 1) * slice_entries) of each query row the row produces
// (block_max_slice_entries of the valid length, a runtime value: every lane takes a share of any history; a slot is
// sized for the whole k_len). A slot (one group phase) holds them entry-major per q-row tile, [q_row][entry][32 rows]:
// an entry's 32 row maxima are one 64-byte run and a run of consecutive entries one contiguous write. Once every lane
// has signalled a phase's sends landed, the slice core turns the slot into row-major rows (block_max_stage_rows at a
// time) and writes each of its query rows' slice to DRAM in one write.
template <uint32_t lanes>
struct MaximaSlices {
    static constexpr uint32_t capacity = indexer_ring_schedule::block_max_slice_entries(k_len_tiles, lanes);
    static constexpr uint32_t row_bytes = capacity * sizeof(uint16_t);
    static constexpr uint32_t entry_bytes = tt::constants::TILE_HEIGHT * sizeof(uint16_t);
    static constexpr uint32_t q_row_bytes = capacity * entry_bytes;  // one q-row tile's rows of a slot
    uint32_t entries;  // a slice's entries: block_max_slice_entries(valid length, lanes) <= capacity
    uint32_t base;     // the slice CB, at the same address on every core
    uint32_t x[lanes], y[lanes];
};

/** Send one q-row's block maxima to the slice cores: run i is the strip's tiles from runs.col[i], whose maxima are
 *  entries from runs.logical[i], runs.width[i] of them. The runs are staged entry-major (32-bit copies of the pooled
 *  rows 0-15 and 16-31), then each run is one write a slice core (two when it crosses a slice boundary). */
template <uint32_t lanes>
inline void send_block_maxima(
    Noc noc, const MaximaSlices<lanes>& slices, uint32_t slot_q_row, const LogicalRuns& runs, uint32_t scratch_addr) {
    using Slices = MaximaSlices<lanes>;
    constexpr uint32_t pooled_tiles = indexer_ring_schedule::block_max_pooled_tiles(k_tiles_per_unit);
    constexpr uint32_t half_words = tt::constants::TILE_HEIGHT / 2 * sizeof(uint16_t) / sizeof(uint32_t);
    CircularBuffer cb(cb_block_max);
    cb.wait_front(pooled_tiles);
    const uint32_t src = cb.get_read_ptr();
    uint32_t staged = 0;
    for (uint32_t run = 0; run < runs.count; ++run) {
        for (uint32_t i = 0; i < runs.width[run]; ++i) {
            const uint32_t c = runs.col[run] + i;
            const auto* lo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                src + indexer_ring_schedule::block_max_datum(c, 0) * sizeof(uint16_t));
            const auto* hi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                src + indexer_ring_schedule::block_max_datum(c, tt::constants::TILE_HEIGHT / 2) * sizeof(uint16_t));
            auto* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr + (staged + i) * Slices::entry_bytes);
            for (uint32_t w = 0; w < half_words; ++w) {
                dst[w] = lo[w];
                dst[half_words + w] = hi[w];
            }
        }
        staged += runs.width[run];
    }
    if (staged == 0) {
        cb.pop_front(pooled_tiles);
        return;
    }
    wait_l1_store(scratch_addr + staged * Slices::entry_bytes - sizeof(uint32_t));
    const uint32_t slot = slices.base + slot_q_row * Slices::q_row_bytes;
    staged = 0;
    for (uint32_t run = 0; run < runs.count; ++run) {
        for (uint32_t done = 0; done < runs.width[run];) {
            const uint32_t entry = runs.logical[run] + done;
            const uint32_t lane = entry / slices.entries;
            if (lane >= lanes) {
                break;  // past every slice: at or past the valid length, never written out
            }
            const uint32_t width = std::min(runs.width[run] - done, (lane + 1) * slices.entries - entry);
            noc.async_write(
                CoreLocalMem<uint32_t>(scratch_addr + (staged + done) * Slices::entry_bytes),
                UnicastEndpoint{},
                width * Slices::entry_bytes,
                {},
                {.noc_x = slices.x[lane],
                 .noc_y = slices.y[lane],
                 .addr = slot + (entry - lane * slices.entries) * Slices::entry_bytes});
            done += width;
        }
        staged += runs.width[run];
    }
    // Sent before the scratch is restaged or the CB pages are released.
    noc.async_writes_flushed();
    cb.pop_front(pooled_tiles);
}

/** Slice core: rows [row0, row0 + count) of a slot (phase-local rows; row0 and count even) as row-major rows of the
 *  slot's first n entries at stage, pitch row_bytes: rows r, r + 1 of an entry are one word, so two entries of two
 *  rows are two loads and two stores. */
template <uint32_t lanes>
inline void slot_rows_to_stage(uint32_t slot, uint32_t row0, uint32_t count, uint32_t n, uint32_t stage) {
    using Slices = MaximaSlices<lanes>;
    constexpr uint32_t entry_words = Slices::entry_bytes / sizeof(uint32_t);
    // Plain (not volatile) accesses so the loads pipeline: the slot's NoC writes landed before the caller's
    // invalidate_l1_cache, and the caller's wait_l1_store orders the stores before the NoC reads the stage.
    for (uint32_t j = 0; j < count; j += 2) {
        const uint32_t row = row0 + j;
        const uint32_t* __restrict in = reinterpret_cast<const uint32_t*>(
            slot + row / tt::constants::TILE_HEIGHT * Slices::q_row_bytes +
            row % tt::constants::TILE_HEIGHT * sizeof(uint16_t));
        uint32_t* __restrict out0 = reinterpret_cast<uint32_t*>(stage + j * Slices::row_bytes);
        uint32_t* __restrict out1 = reinterpret_cast<uint32_t*>(stage + (j + 1) * Slices::row_bytes);
        uint32_t e = 0;
#pragma GCC unroll 4
        for (; e + 1 < n; e += 2) {
            const uint32_t a = in[e * entry_words], b = in[(e + 1) * entry_words];
            out0[e / 2] = (a & 0xFFFFu) | (b << 16);
            out1[e / 2] = (a >> 16) | (b & 0xFFFF0000u);
        }
        if (e < n) {
            const uint32_t a = in[e * entry_words];
            reinterpret_cast<uint16_t*>(out0)[e] = a & 0xFFFFu;
            reinterpret_cast<uint16_t*>(out1)[e] = a >> 16;
        }
    }
}

void kernel_main() {
    IZ_INIT();
    fence_bytes = 0;
    constexpr uint32_t schedule_blocks = get_named_compile_time_arg_val("schedule_blocks");
    constexpr uint32_t schedule_cols = get_named_compile_time_arg_val("schedule_cols");
    constexpr uint32_t schedule_groups = get_named_compile_time_arg_val("schedule_groups");
    constexpr uint32_t schedule_group_rows = get_named_compile_time_arg_val("schedule_group_rows");
    constexpr uint32_t schedule_ring_size = get_named_compile_time_arg_val("schedule_ring_size");
    constexpr uint32_t schedule_units = get_named_compile_time_arg_val("schedule_units");
    const uint32_t out_addr = get_common_arg_val<uint32_t>(indexer_common::writer::Output);
    // Banded schedule (matches reader/compute): group-phase x band rectangle.
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    constexpr uint32_t group_stride = schedule_group_rows;
    constexpr uint32_t num_groups = schedule_groups;
    const auto schedule = indexer_schedule::for_core<fused_ring_enabled>(
        core_id, group_stride, {schedule_ring_size, schedule_units, 0, 0, schedule_blocks, schedule_cols});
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
        chunk_start_tiles = bounds->chunk_start_tiles;
        straddle_q_tiles = bounds->straddle_q_tile;
        straddle_jump_tiles_rt = bounds->straddle_jump_tiles;
        wmeta.pop_front(1);
    }
    const uint32_t chunk_start_keys = chunk_start_tiles * tt::constants::TILE_WIDTH;
    const uint32_t straddle_q_keys = straddle_q_tiles * tt::constants::TILE_WIDTH;
    const uint32_t straddle_jump_keys = straddle_jump_tiles_rt * tt::constants::TILE_WIDTH;

    constexpr auto out_args = TensorAccessorArgs<num_common_ct_args + 6>();
    const auto out_acc = TensorAccessor(out_args, out_addr, page_bytes);
    // The maxima tensor's accessor follows the metadata pair (the output's stands in without block maxima).
    constexpr auto max_args = TensorAccessorArgs<metadata_args_base + 2>();
    constexpr uint32_t max_arg0 = indexer_common::writer::Count + shard_physical_sp;
    const auto max_acc = TensorAccessor(
        max_args, block_max_out ? get_common_arg_val<uint32_t>(max_arg0) : 0, k_len_tiles * sizeof(uint16_t));
    constexpr NocOptions max_opts = decltype(max_args)::is_dram ? NocOptions::POSTED : NocOptions::DEFAULT;
    // Block maxima are produced only from block_max_from_tiles (see block_max_from_length).
    const bool write_maxima = block_max_out && kv_len_tiles >= block_max_from_tiles;
    constexpr uint32_t lanes = schedule_blocks * schedule_cols;
    constexpr uint32_t slice_phases = indexer_ring_schedule::block_max_slice_phases(num_groups);
    constexpr uint32_t phase_rows = q_tiles_per_unit * tt::constants::TILE_HEIGHT;
    using Slices = MaximaSlices<lanes>;
    Slices slices;
    constexpr uint32_t stage_rows = indexer_ring_schedule::block_max_stage_rows;
    static_assert(phase_rows % stage_rows == 0, "indexer_score: block maxima stage rows");
    static_assert(
        !block_max_out || block_max_scratch_bytes >=
                              indexer_ring_schedule::block_max_scratch_bytes(k_tiles_per_unit, Slices::capacity),
        "indexer_score: block maxima scratch size");
    const uint32_t scratch_addr = block_max_out ? CircularBuffer(cb_pool_scratch).get_write_ptr() : 0;
    // After the maxima buffer: the landed and the freed semaphore of each slice slot (phase % slice_phases), then the
    // physical x of each column and y of each row. Per slot, so a count only ever covers the slot's current phase.
    const auto slice_semaphore = [](uint32_t arg) {
        return Semaphore<>(block_max_out ? get_common_arg_val<uint32_t>(arg) : 0);
    };
    Semaphore<> landed[2] = {slice_semaphore(max_arg0 + 1), slice_semaphore(max_arg0 + 2)};
    Semaphore<> freed[2] = {slice_semaphore(max_arg0 + 3), slice_semaphore(max_arg0 + 4)};
    // This core's slice: entries [slice_first, slice_end) below the valid length (slices sized by it, every core
    // alike).
    slices.entries = indexer_ring_schedule::block_max_slice_entries(std::min(kv_len_tiles, k_len_tiles), lanes);
    const uint32_t slice_first = schedule.band_start * slices.entries;
    const uint32_t slice_end = std::min(slice_first + slices.entries, std::min(kv_len_tiles, k_len_tiles));
    if constexpr (block_max_out) {
        constexpr uint32_t xs = max_arg0 + 5, ys = xs + schedule_cols;
        slices.base = CircularBuffer(cb_max_slice).get_write_ptr();
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const uint32_t block = lane % schedule_blocks;  // lane = block + col * blocks (indexer_schedule)
            slices.x[lane] = get_common_arg_val<uint32_t>(xs + lane / schedule_blocks);
            slices.y[lane] = get_common_arg_val<uint32_t>(ys + block * schedule_group_rows + row_group0);
        }
    }
#ifdef INDEXER_SCORE_BLOCK_EPILOGUE
    // bring-up fork: the epilogue tensors' addresses follow the shard order and main's block maxima words
    constexpr uint32_t ep_arg0 = get_named_compile_time_arg_val("ep_arg0");
    EpCtx ep{
        TensorAccessor(ep_bias_args, get_common_arg_val<uint32_t>(ep_arg0), ep_bias_tile_bytes),
        TensorAccessor(ep_max_args, get_common_arg_val<uint32_t>(ep_arg0 + 1), ep_max_page_bytes),
        chunk_start_keys,
        straddle_q_keys,
        straddle_jump_keys};
    for (uint32_t i = 0; i < ep_bias_slots; ++i) {
        ep_bias_tag[i] = 0xFFFFFFFFu;
    }
#endif

    Noc noc;

    WorkUnitSpan span;
    span.set_valid_k_len_tiles(kv_len_tiles);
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
            invalidate_l1_cache();  // the lanes' NoC writes landed in the slot
            const uint32_t group = row_group0 + phase * group_stride;
            const uint32_t src = slices.base + (phase % slice_phases) * phase_rows * Slices::row_bytes;
            const uint32_t n = slice_end - slice_first;
            // Two stages of block_max_stage_rows rows: a stage is refilled once the writes from it two blocks back
            // are flushed (the flush before each block's writes).
            for (uint32_t row0 = 0; row0 < phase_rows; row0 += stage_rows) {
                const uint32_t stage = scratch_addr + (row0 / stage_rows % 2) * stage_rows * Slices::row_bytes;
                slot_rows_to_stage<lanes>(src, row0, stage_rows, n, stage);
                wait_l1_store(stage + (stage_rows - 1) * Slices::row_bytes + (n - 1) * sizeof(uint16_t));
                noc.async_writes_flushed<max_opts>();
                for (uint32_t j = 0; j < stage_rows; ++j) {
                    noc.async_write<max_opts>(
                        CoreLocalMem<uint32_t>(stage + j * Slices::row_bytes),
                        max_acc,
                        n * sizeof(uint16_t),
                        {},
                        {.page_id = group * phase_rows + row0 + j, .offset_bytes = slice_first * sizeof(uint16_t)});
                }
            }
            noc.async_writes_flushed<max_opts>();
        }
        if (phase + slice_phases < num_groups) {
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                freed[phase % slice_phases].up(noc, slices.x[lane], slices.y[lane], 1);
            }
        }
    };

    for (uint32_t phase = 0; phase < num_groups; ++phase) {
        if constexpr (block_max_out) {
            // This phase reuses the slice rows of phase - slice_phases: wait until every slice core wrote them out.
            if (write_maxima && phase >= slice_phases) {
                freed[phase % slice_phases].wait_min(lanes * (phase / slice_phases));
            }
        }
        auto ring_schedule = indexer_ring_schedule::
            for_lane<shard_physical_sp, k_len_tiles, k_tiles_per_unit, schedule_blocks, schedule_cols>(band0);
        const uint32_t group = row_group0 + phase * group_stride;
#ifdef INDEXER_SCORE_RANGES
        {  // PB.7C: this group's range: the columns it wrote (kv_len) and its causal geometry for the epilogue
            constexpr uint32_t ranges_base = get_named_compile_time_arg_val("ranges_base");
            const auto range = indexer_ranges::find(
                [](uint32_t i) { return get_common_arg_val<uint32_t>(i); }, ranges_base, group * q_tiles_per_unit);
            shard_span.set_valid_k_len_tiles(range.kv_len_tiles);
#ifdef INDEXER_SCORE_BLOCK_EPILOGUE
            ep.chunk_start_keys = range.chunk_start_tiles * tt::constants::TILE_WIDTH;
#endif
        }
#endif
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
                            noc, slices, (phase % slice_phases) * q_tiles_per_unit + q_row, runs, scratch_addr);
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
                            write_shard_major_strip(noc, out_acc, page_row_start, runs, valid_w EP_ARG);
                        } else {
                            write_strip(noc, out_acc, page_row_start, k_tile0, valid_w EP_ARG);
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
            for (uint32_t phase = num_groups + 1 - slice_phases; phase < num_groups; ++phase) {
                write_slice(phase);
            }
            // Posted writes return no acks: as for the scores (see posted_out), one non-posted write per DRAM bank
            // after them -- the first rows of the last phase, restaged from the slot and rewritten -- covers them.
            if (max_opts == NocOptions::POSTED && slice_first < slice_end) {
                static_assert(
                    NUM_DRAM_BANKS <= 2 * indexer_ring_schedule::block_max_stage_rows, "fence rows exceed the stage");
                constexpr uint32_t fence_rows = (NUM_DRAM_BANKS + 1) / 2 * 2;
                constexpr uint32_t fence_entries = NOC_DRAM_WRITE_ALIGNMENT_BYTES / sizeof(uint16_t);
                const uint32_t n = std::min<uint32_t>(slice_end - slice_first, fence_entries);
                const uint32_t src = slices.base + ((num_groups - 1) % slice_phases) * phase_rows * Slices::row_bytes;
                const uint32_t page0 = (row_group0 + (num_groups - 1) * group_stride) * phase_rows;
                slot_rows_to_stage<lanes>(src, 0, fence_rows, n, scratch_addr);
                wait_l1_store(scratch_addr + (fence_rows - 1) * Slices::row_bytes + (n - 1) * sizeof(uint16_t));
                for (uint32_t rr = 0; rr < NUM_DRAM_BANKS; ++rr) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(scratch_addr + rr * Slices::row_bytes),
                        max_acc,
                        n * sizeof(uint16_t),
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
    IZ_EMIT_ONE(WStrip);
    IZ_EMIT_ONE(WWrite);
}
