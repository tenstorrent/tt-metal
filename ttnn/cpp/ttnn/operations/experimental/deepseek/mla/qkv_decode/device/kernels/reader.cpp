// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reads x (one row = k_tiles 1x32 tiles) and this core's phase-1 weight columns; then its phase-2 inputs (w_q_b
// columns, RoPE tables, kv_gamma tiles). Once every phase-1 column has landed in `row` (the `arrived` semaphore
// reaches n1), lays the row's q_a / kv tiles out as 32x32 tiles for compute: row 0 of each is the data (its two
// 32 B halves at the first row of faces 0 and 1); the other rows are never read by anything downstream.
// Fused indexer: the indexer query's w columns ride with the q tiles (idx_wq_b after w_q_b); the key cores also get
// the key tiles, k_norm and a ones tile; every core copies the row's head weights into its shard of idx_w_out.
// Absorb: this core's W_uk columns stream with w_q_b; once the root has multicast every head's q_nope row (qn_flag),
// each of its q_lat tiles gets its head's q_nope as 32x32 tiles.
// tokens T > 1: row tiles are [T, 32] (T * 64 B); each phase-1 core reads its own K range of x; rows 0..T-1 of the
// phase-2 tiles are the tokens and the rest is zeroed (the per-row norms' Gram matrix reads every row); ones and
// identity tiles for those norms; token t's head weights into row t of idx_w_out's shard.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek/mla/qkv_decode/device/kernels/run_order.hpp"

namespace {
constexpr uint32_t CB_X = 0, CB_W1 = 1, CB_ROW = 3, CB_QA = 4, CB_WQB = 5, CB_CS = 12, CB_TRANS = 13, CB_KV = 15,
                   CB_GAMMA = 16, CB_IK = 20, CB_IKN = 21, CB_ONES = 22, CB_PART = 11, CB_QN_ROW = 27, CB_QN = 28,
                   CB_WUK = 29, CB_IDENT = 31, CB_SCALE_Q = 6, CB_MQA_TABLE = 20, CB_MQA_RM = 23, CB_MQA_CHUNKS = 25,
                   CB_MQA_TILES = 24, CB_KV_NEW = 21;

// `count` consecutive [T, 32] bf16 tiles (T * 64 B each: face 0's T rows of 32 B, then face 1's) at `src` -> rows
// 0..T-1 of the consecutive 32x32 bf16 tiles at `dst` (`dst_stride` B apart): two local NoC reads per tile on a preset
// state (this core, T * 32 B). The caller waits with noc_async_read_barrier. (Copied word by word on this RISC-V, the
// 64 q_a tiles took ~10 us at T = 1 and ~22 us at T = 2, on the critical path between the row and phase 2.)
template <uint32_t T>
FORCE_INLINE void row_tiles_to_full(uint32_t src, uint32_t dst, uint32_t count, uint32_t dst_stride) {
    constexpr uint32_t kFaceBytes = 16 * 16 * 2;
    noc_async_read_one_packet_set_state(get_noc_addr(src), T * 32);
    for (uint32_t t = 0; t < count; ++t) {
        noc_async_read_one_packet_with_state(src, dst);
        noc_async_read_one_packet_with_state(src + T * 32, dst + kFaceBytes);
        src += T * 64;
        dst += dst_stride;
    }
}

// Zeroes [addr, addr + bytes) from the core's hardware zero region (async: noc_async_read_barrier before writing it).
FORCE_INLINE void zero_l1_async(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + off, bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE);
    }
}

// A bf16 32x32 tile: the identity (1.0 on the diagonal: face (r / 16) * 3, row r % 16, column r % 16), or all ones.
// Zeroed / replicated by local NoC reads (word by word on this RISC-V a tile takes ~3 us). barrier() waits for them.
template <typename Barrier>
FORCE_INLINE void fill_ident(uint32_t addr, uint32_t bytes, const Barrier& barrier) {
    zero_l1_async(addr, bytes);
    barrier();
    auto* id16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
    for (uint32_t r = 0; r < 32; ++r) {
        id16[(r / 16) * 3 * 256 + (r % 16) * 16 + (r % 16)] = 0x3F80;
    }
}
template <typename Barrier>
FORCE_INLINE void fill_ones(uint32_t addr, uint32_t bytes, const Barrier& barrier) {
    constexpr uint32_t kSeedBytes = 128;
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t w = 0; w < kSeedBytes / sizeof(uint32_t); ++w) {
        ones[w] = 0x3F803F80;  // bf16 1.0, 1.0
    }
    for (uint32_t have = kSeedBytes; have < bytes; have *= 2) {
        noc_async_read(get_noc_addr(addr), addr + have, have < bytes - have ? have : bytes - have);
        barrier();
    }
}

// flash_mqa_decode's kv rows on this core (its S-block's chunks of its token's picks), read in the background: next()
// issues one row, on transaction ids 1 .. kIds (one a chunk), and the kernel's other reads meanwhile take kOwnId, so
// those are waited for without the rows. Not id 0: every untagged transaction of the core's NIU counts there, not only
// this kernel's. poll() hands compute, which tilizes them, each chunk once all of it has landed.
template <typename Cache>
struct MqaRows {
    static constexpr uint32_t kChunkRows = 64, kHeaderWords = 4, kIds = 4, kOwnId = kIds + 1;
    static constexpr uint32_t kRowBytes =
        (get_named_compile_time_arg_val("kv_lora_t") + get_named_compile_time_arg_val("rope_t")) * 64;
    static constexpr uint32_t kSBlocks = get_named_compile_time_arg_val("mqa_s_blocks");
    static constexpr uint32_t kBlockRows = get_named_compile_time_arg_val("mqa_block_rows");
    static constexpr uint32_t kChunkTiles = kChunkRows / 32 * (kRowBytes / 64);
    const Cache& cache;
    const uint32_t* table;  // the kv cache's page table
    const uint32_t* picks;  // {count, 3 unused, keys}
    uint32_t dst;
    uint32_t first;  // the current chunk's first pick; done once it passes the count
    uint32_t r = 0;
    uint32_t issued = 0, pushed = 0;  // chunks

    // the cache row holding key (a position of the conversation)
    FORCE_INLINE uint32_t cache_row(uint32_t key) const {
        return table[key / kBlockRows] * kBlockRows + key % kBlockRows;
    }
    FORCE_INLINE uint32_t num_chunks() const {
        constexpr uint32_t stride = kSBlocks * kChunkRows;
        return more() ? (picks[0] - first + stride - 1) / stride : 0;  // before the first next()
    }
    FORCE_INLINE bool more() const { return first < picks[0]; }
    FORCE_INLINE bool pending() const { return more() || pushed < issued; }
    FORCE_INLINE void poll() {
        if (pushed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, pushed % kIds + 1)) {
            cb_push_back(CB_MQA_RM, kChunkTiles);
            ++pushed;
        }
    }
    FORCE_INLINE void next() {
        while (issued - pushed == kIds) {  // the chunk's id is still in flight
            poll();
        }
        const uint32_t i = first + r;
        const uint32_t key = picks[kHeaderWords + i];
        noc_async_read_set_trid(issued % kIds + 1);
        noc_async_read(cache.get_noc_addr(cache_row(key)), dst, kRowBytes);
        noc_async_read_set_trid(kOwnId);
        dst += kRowBytes;
        if (++r < kChunkRows && i + 1 == picks[0]) {
            // the rows past the valid ones are masked: any finite row does
            noc_async_read_set_trid(issued % kIds + 1);
            zero_l1_async(dst, (kChunkRows - r) * kRowBytes);
            noc_async_read_set_trid(kOwnId);
            dst += (kChunkRows - r) * kRowBytes;
            r = kChunkRows;
        }
        if (r == kChunkRows) {
            r = 0;
            first += kSBlocks * kChunkRows;
            ++issued;
        }
    }
    FORCE_INLINE void finish() {
        while (more()) {
            next();
            poll();
        }
        while (pushed < issued) {
            poll();
        }
        noc_async_read_set_trid(0);
    }
};
}  // namespace

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t n1 = get_named_compile_time_arg_val("n1");
    constexpr uint32_t q_lora_t = get_named_compile_time_arg_val("q_lora_t");
    constexpr uint32_t kv_lora_t = get_named_compile_time_arg_val("kv_lora_t");
    constexpr uint32_t rope_t = get_named_compile_time_arg_val("rope_t");
    constexpr uint32_t kv_t = get_named_compile_time_arg_val("kv_t");
    constexpr uint32_t t_q = get_named_compile_time_arg_val("t_q");
    // w_q_b streams through CB_WQB in wqb_chunks k-chunks (1 = prefetched whole)
    constexpr uint32_t wqb_chunks = get_named_compile_time_arg_val("wqb_chunks");
    constexpr uint32_t wqb_kc = q_lora_t / wqb_chunks;
    constexpr uint32_t q_tiles = get_named_compile_time_arg_val("q_tiles");
    // core-sharded weights (L1 WIDTH_SHARDED in the core layout): the CB is this core's shard, already in place --
    // reserved and pushed, never read
    constexpr uint32_t w1_local = get_named_compile_time_arg_val("w1_local");
    constexpr uint32_t wqb_local = get_named_compile_time_arg_val("wqb_local");
    constexpr uint32_t wuk_local = get_named_compile_time_arg_val("wuk_local");
    constexpr uint32_t max_p1 = get_named_compile_time_arg_val("max_p1");
    constexpr uint32_t max_kv = get_named_compile_time_arg_val("max_kv");
    constexpr uint32_t arrived_sem = get_named_compile_time_arg_val("arrived_sem");
    // x is the [q_a | c | k_rope] row: 1 row-major, 2 row 0 of 32x32 tiles
    constexpr uint32_t pre_row = get_named_compile_time_arg_val("pre_row");
    constexpr uint32_t n_row = get_named_compile_time_arg_val("n_row");
    constexpr uint32_t total_q = get_named_compile_time_arg_val("total_q");
    constexpr uint32_t ik_t = get_named_compile_time_arg_val("ik_t");
    constexpr uint32_t w_t = get_named_compile_time_arg_val("w_t");
    constexpr uint32_t max_ik = get_named_compile_time_arg_val("max_ik");
    constexpr uint32_t w1_cols = get_named_compile_time_arg_val("w1_cols");    // phase-1 weight width (tiles)
    constexpr uint32_t row_wait = get_named_compile_time_arg_val("row_wait");  // arrived once the row is whole
    // qkv_a_split: the phase-2 weights wait until this chip's phase-1 columns are done (arrived >= p2_gate), so the
    // critical-path phase-1 reads get the DRAM to themselves; w_q_b then streams while the row is gathered
    constexpr uint32_t p2_gate = get_named_compile_time_arg_val("p2_gate");
    // qa_stream: `arrived` counts the chips' runs core 0 has forwarded, in RunOrder; q_a goes to compute a run at a
    // time, at its place in CB_QA
    constexpr uint32_t qa_stream = get_named_compile_time_arg_val("qa_stream");
    constexpr uint32_t per_t = get_named_compile_time_arg_val("per_t");
    constexpr uint32_t ring = get_named_compile_time_arg_val("idx_ring_size");
    constexpr uint32_t absorb = get_named_compile_time_arg_val("absorb");
    constexpr uint32_t t_a = get_named_compile_time_arg_val("t_a");
    constexpr uint32_t a_cols = get_named_compile_time_arg_val("a_cols");
    constexpr uint32_t nope_t = get_named_compile_time_arg_val("nope_t");
    constexpr uint32_t qn_flag = get_named_compile_time_arg_val("qn_flag");
    constexpr uint32_t ks = get_named_compile_time_arg_val("ks");
    constexpr uint32_t p1_part_sem = get_named_compile_time_arg_val("p1_part_sem");
    constexpr uint32_t x_sem = get_named_compile_time_arg_val("x_sem");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t kRowTileBytes = 64 * tokens;  // a [T, 32] bf16 row tile
    constexpr uint32_t n_cores = get_named_compile_time_arg_val("n_cores");
    constexpr uint32_t norm_core = get_named_compile_time_arg_val("norm_core");  // n_cores: none
    constexpr uint32_t sq_sem = get_named_compile_time_arg_val("sq_sem");
    constexpr uint32_t cs_sem = get_named_compile_time_arg_val("cs_sem");

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w1_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wqb_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<wqb_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto trans_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<trans_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto qa_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto iwq_args = TensorAccessorArgs<qa_args.next_compile_time_args_offset()>();
    constexpr auto ikn_args = TensorAccessorArgs<iwq_args.next_compile_time_args_offset()>();
    constexpr auto ikc_args = TensorAccessorArgs<ikn_args.next_compile_time_args_offset()>();
    constexpr auto ipt_args = TensorAccessorArgs<ikc_args.next_compile_time_args_offset()>();
    constexpr auto iwo_args = TensorAccessorArgs<ipt_args.next_compile_time_args_offset()>();
    constexpr auto qr_args = TensorAccessorArgs<iwo_args.next_compile_time_args_offset()>();
    constexpr auto qi_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    constexpr auto wuk_args = TensorAccessorArgs<qi_args.next_compile_time_args_offset()>();
    constexpr auto mqa_picks_args = TensorAccessorArgs<wuk_args.next_compile_time_args_offset()>();
    constexpr auto mqa_table_args = TensorAccessorArgs<mqa_picks_args.next_compile_time_args_offset()>();
    constexpr uint32_t mqa_cores = get_named_compile_time_arg_val("mqa_cores");  // 0: none

    uint32_t arg = 0;
    const uint32_t num_p1 = get_arg_val<uint32_t>(arg++);
    uint32_t p1[max_p1];
    for (uint32_t s = 0; s < max_p1; ++s) {
        p1[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_q = get_arg_val<uint32_t>(arg++);
    const uint32_t q_first = get_arg_val<uint32_t>(arg++);
    const uint32_t num_kv = get_arg_val<uint32_t>(arg++);
    uint32_t kv[max_kv];
    for (uint32_t s = 0; s < max_kv; ++s) {
        kv[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_ik = get_arg_val<uint32_t>(arg++);
    arg += max_ik;
    const uint32_t num_a = get_arg_val<uint32_t>(arg++);
    const uint32_t a_first = get_arg_val<uint32_t>(arg++);
    const bool is_norm = get_arg_val<uint32_t>(arg++) == norm_core;  // this core computes q_a's norm
    const uint32_t k0 = get_arg_val<uint32_t>(arg++);
    const uint32_t k1 = get_arg_val<uint32_t>(arg++);
    const uint32_t part = get_arg_val<uint32_t>(arg++);
    arg += 2;  // the column owner's NoC x / y: the writer's
    const uint32_t chip = get_arg_val<uint32_t>(arg++);  // this chip's place on the line
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t wqb_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(arg++);
    arg += 3;  // cos, sin, trans_mat: core cs_root's writer
    const uint32_t cache_addr = get_arg_val<uint32_t>(arg++);
    arg += 3;  // cache_pos, q, q_a: the writer's
    const uint32_t iwq_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ikn_addr = get_arg_val<uint32_t>(arg++);
    arg += 2;  // idx_key_cache, idx_page_table
    const uint32_t w_out_addr = get_arg_val<uint32_t>(arg++);
    arg += 2;  // q_rope, q_idx: the writer's
    const uint32_t wuk_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mqa_picks_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mqa_table_addr = get_arg_val<uint32_t>(arg++);
    arg += 1;                                                 // mqa_rows: compute tilizes into it
    const uint32_t mqa_index = get_arg_val<uint32_t>(arg++);  // this core among flash_mqa_decode's; n_cores: none

    const auto x = TensorAccessor(x_args, x_addr);
    const auto w1 = TensorAccessor(w1_args, w1_addr);
    const auto wqb = TensorAccessor(wqb_args, wqb_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const auto iwq = TensorAccessor(iwq_args, iwq_addr);
    const auto ikn = TensorAccessor(ikn_args, ikn_addr);
    const auto wuk = TensorAccessor(wuk_args, wuk_addr);

    CircularBuffer cb_x(CB_X), cb_w1(CB_W1), cb_qa(CB_QA), cb_wqb(CB_WQB), cb_cs(CB_CS), cb_trans(CB_TRANS),
        cb_kv(CB_KV), cb_gamma(CB_GAMMA), cb_row(CB_ROW), cb_ik(CB_IK), cb_ikn(CB_IKN), cb_ones(CB_ONES),
        cb_wuk(CB_WUK), cb_qn(CB_QN), cb_qn_row(CB_QN_ROW);

    const auto cache = TensorAccessor(cache_args, cache_addr);
    const uint32_t mqa_table_l1 = CircularBuffer(CB_MQA_TABLE).get_write_ptr();
    constexpr uint32_t kMqaTokenCores = mqa_cores > 0 ? mqa_cores / tokens : 1;
    const auto* const mqa_picks = reinterpret_cast<const uint32_t*>(mqa_picks_addr) +
                                  mqa_index / kMqaTokenCores * get_named_compile_time_arg_val("mqa_picks_words");
    MqaRows<decltype(cache)> mqa{
        cache,
        reinterpret_cast<const uint32_t*>(mqa_table_l1),
        mqa_picks,
        CircularBuffer(CB_MQA_RM).get_write_ptr(),
        mqa_index % MqaRows<decltype(cache)>::kSBlocks * MqaRows<decltype(cache)>::kChunkRows};
    const bool has_mqa = mqa_cores > 0 && mqa_index < mqa_cores;
    if (has_mqa) {  // waited for with x
        cb_reserve_back(CB_MQA_CHUNKS, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_MQA_CHUNKS)) = mqa.num_chunks();
        cb_push_back(CB_MQA_CHUNKS, 1);
        noc_async_read_set_trid(MqaRows<decltype(cache)>::kOwnId);
        noc_async_read(
            TensorAccessor(mqa_table_args, mqa_table_addr).get_noc_addr(0),
            mqa_table_l1,
            get_named_compile_time_arg_val("mqa_table_bytes"));
    }
    // the kernel's own reads, not the background kv rows
    const auto read_barrier = [has_mqa] {
        if (has_mqa) {
            noc_async_read_barrier_with_trid(MqaRows<decltype(cache)>::kOwnId);
        } else {
            noc_async_read_barrier();
        }
    };

    // waits for *sem >= value, issuing the background kv rows meanwhile (only once the page table is in)
    const auto wait_min = [has_mqa, &mqa](uint32_t sem_addr, uint32_t value) {
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        if (has_mqa) {
            invalidate_l1_cache();
            while (*sem < value && mqa.pending()) {
                if (mqa.more()) {
                    mqa.next();
                }
                mqa.poll();
                invalidate_l1_cache();
            }
        }
        noc_semaphore_wait_min(sem, value);
        invalidate_l1_cache();
    };

    // ---- phase 1: x and this core's [K, 32] weight columns ----
    bool ident_pushed = false;
    if (num_p1 > 0) {
        // x arrives by core 0's multicast (x_sem): it is one DRAM page, which every phase-1 core reading would
        // queue on one bank. tokens > 1: x is k_tiles [T, 32] pages over the banks; this core reads its K range
        cb_x.reserve_back(k_tiles);
        if constexpr (tokens > 1) {
            const uint32_t x_tile_bytes = get_tile_size(CB_X);
            for (uint32_t k = k0; k < k1; ++k) {
                noc_async_read_page(k, x, cb_x.get_write_ptr() + k * x_tile_bytes);
            }
        }
        const uint32_t w_tile_bytes = get_tile_size(CB_W1);
        for (uint32_t s = 0; s < num_p1; ++s) {
            cb_w1.reserve_back(k1 - k0);
            uint32_t dst = cb_w1.get_write_ptr();
            if constexpr (!w1_local) {
                for (uint32_t k = k0; k < k1; ++k) {
                    noc_async_read_page(k * w1_cols + p1[s], w1, dst);
                    dst += w_tile_bytes;
                }
            }
            read_barrier();
            if (s == 0) {
                if constexpr (tokens == 1) {
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(x_sem)), 1);
                    invalidate_l1_cache();
                }
                cb_x.push_back(k_tiles);
            }
            cb_w1.push_back(k1 - k0);
        }
        if constexpr (ks > 1) {
            if (part == 0) {
                // the column's other K pieces land in CB_PART (one 1x32 fp32 tile each, from their cores' writers);
                // the owner's compute adds them through an identity tile
                // (tokens > 1: the same tile then serves phase 2's norms; compute pops it at the end)
                CircularBuffer cb_ident(CB_IDENT), cb_part(CB_PART);
                cb_ident.reserve_back(1);
                fill_ident(cb_ident.get_write_ptr(), get_tile_size(CB_IDENT), read_barrier);
                cb_ident.push_back(1);
                ident_pushed = true;
                cb_part.reserve_back(ks - 1);
                wait_min(get_semaphore(p1_part_sem), ks - 1);
                cb_part.push_back(ks - 1);
            }
        }
    }

    if (has_mqa && num_p1 == 0) {
        read_barrier();  // the page table
    }

    if constexpr (tokens > 1 && pre_row == 0) {
        // rows T..31 of the phase-2 tiles zeroed while phase 1 runs and the row is gathered (the barrier below): the
        // per-row norms' Gram matrix multiplies every row by the tokens' (stale L1 there could hold NaN). q_a's only
        // where its norm is computed: the matmul's rows T..31 come from those rows alone and are never read
        const uint32_t full = get_tile_size(CB_QA);
        if (is_norm || (num_q > 0 && norm_core == n_cores)) {
            zero_l1_async(cb_qa.get_write_ptr(), q_lora_t * full);
        }
        if (num_kv > 0) {
            zero_l1_async(cb_kv.get_write_ptr(), kv_t * full);
        }
        if (num_ik > 0) {
            zero_l1_async(cb_ik.get_write_ptr(), ik_t * full);
        }
    }

    // ---- phase 2 inputs, streamed while phase 1 runs (qkv_a_split: while the row is gathered) ----
    if constexpr (p2_gate > 0 && !wqb_local) {
        if (num_p1 == 0) {
            wait_min(get_semaphore(arrived_sem), p2_gate);
        }
    }
    if (num_q > 0) {
        const uint32_t tile_bytes = get_tile_size(CB_WQB);
        cb_wqb.reserve_back(wqb_kc * t_q);
        uint32_t dst = cb_wqb.get_write_ptr();
        for (uint32_t k = 0; k < (wqb_local ? 0u : wqb_kc); ++k) {
            for (uint32_t j = 0; j < t_q; ++j) {
                if (j < num_q) {
                    const uint32_t g = q_first + j;  // q's tiles, then the indexer query's
                    if (g < q_tiles) {
                        noc_async_read_page(k * q_tiles + g, wqb, dst);
                    } else {
                        noc_async_read_page(k * (total_q - q_tiles) + (g - q_tiles), iwq, dst);
                    }
                }
                dst += tile_bytes;
            }
        }
    }
    if constexpr (absorb) {
        if (num_a > 0) {
            // head h's W_uk at columns [h * kv_lora_t, ...): q_lat tile a is column a, nope_t tiles down
            const uint32_t tile_bytes = get_tile_size(CB_WUK);
            cb_wuk.reserve_back(nope_t * t_a);
            const uint32_t dst = cb_wuk.get_write_ptr();
            for (uint32_t j = 0; j < (wuk_local ? 0u : num_a); ++j) {
                for (uint32_t k = 0; k < nope_t; ++k) {
                    noc_async_read_page(k * a_cols + a_first + j, wuk, dst + (j * nope_t + k) * tile_bytes);
                }
            }
        }
    }
    uint32_t num_latent = 0;
    for (uint32_t s = 0; s < num_kv; ++s) {
        num_latent += kv[s] < kv_lora_t ? 1u : 0u;
    }
    if (num_latent > 0) {
        const uint32_t tile_bytes = get_tile_size(CB_GAMMA);
        cb_gamma.reserve_back(num_latent);
        uint32_t dst = cb_gamma.get_write_ptr();
        for (uint32_t s = 0; s < num_kv; ++s) {
            if (kv[s] < kv_lora_t) {
                noc_async_read_page(kv[s], gamma, dst);
                dst += tile_bytes;
            }
        }
    }
    if (num_ik > 0) {
        const uint32_t tile_bytes = get_tile_size(CB_IKN);
        cb_ikn.reserve_back(2 * ik_t);
        for (uint32_t u = 0; u < 2 * ik_t; ++u) {
            noc_async_read_page(u, ikn, cb_ikn.get_write_ptr() + u * tile_bytes);
        }
    }
    const bool phase2 = num_q > 0 || num_kv > 0 || num_ik > 0 || is_norm;
    if (num_ik > 0 || (tokens > 1 && phase2)) {
        cb_ones.reserve_back(1);
        fill_ones(cb_ones.get_write_ptr(), get_tile_size(CB_ONES), read_barrier);
        cb_ones.push_back(1);
    }
    if constexpr (tokens > 1) {
        if (phase2 && !ident_pushed) {
            CircularBuffer cb_ident(CB_IDENT);
            cb_ident.reserve_back(1);
            fill_ident(cb_ident.get_write_ptr(), get_tile_size(CB_IDENT), read_barrier);
            cb_ident.push_back(1);
        }
    }
    if (phase2) {
        cb_cs.reserve_back(2 * rope_t);  // both by core cs_root's multicast
        cb_trans.reserve_back(1);
        wait_min(get_semaphore(cs_sem), 1);
    }
    read_barrier();
    if (num_q > 0) {
        cb_wqb.push_back(wqb_kc * t_q);
    }
    if (num_latent > 0) {
        cb_gamma.push_back(num_latent);
    }
    if (phase2) {
        cb_cs.push_back(2 * rope_t);
        cb_trans.push_back(1);
    }
    if (num_ik > 0) {
        cb_ikn.push_back(2 * ik_t);
    }
    if constexpr (absorb) {
        if (num_a > 0) {
            cb_wuk.push_back(nope_t * t_a);
        }
    }
    if (phase2 || w_t > 0) {
        // ---- the gathered row: phase 1's multicasts, or x itself when it is precomputed ----
        const uint32_t row = cb_row.get_write_ptr();
        if constexpr (pre_row == 1) {
            noc_async_read(x.get_noc_addr(0), row, n_row * 64);  // the ROW_MAJOR page's first n_row 1x32 tiles
            read_barrier();
        } else if constexpr (pre_row == 2) {
            // row 0 of tile t: the first 32 B of faces 0 and 1
            constexpr uint32_t kFaceBytes = 16 * 16 * 2;
            for (uint32_t t = 0; t < n_row; ++t) {
                noc_async_read(x.get_noc_addr(t, 0), row + t * 64, 32);
                noc_async_read(x.get_noc_addr(t, kFaceBytes), row + t * 64 + 32, 32);
            }
            read_barrier();
        } else {
            if constexpr (qa_stream) {
                if (num_q > 0 || is_norm || num_kv > 0) {
                    const uint32_t full = get_tile_size(CB_QA);
                    // the row's tiles [base, base + count) of slots [first, first + per_t) to their places in cb
                    const auto take =
                        [&](CircularBuffer& cb, uint32_t at, uint32_t first, uint32_t base, uint32_t count) {
                            const uint32_t lo = first > base ? first : base;
                            const uint32_t hi = first + per_t < base + count ? first + per_t : base + count;
                            if (lo < hi) {
                                row_tiles_to_full<tokens>(
                                    row + lo * kRowTileBytes, at + (lo - base) * full, hi - lo, full);
                                read_barrier();
                                cb.push_back(hi - lo);
                            }
                        };
                    const bool qa = num_q > 0 || is_norm;
                    if (qa) {
                        cb_qa.reserve_back(q_lora_t);
                    }
                    if (num_kv > 0) {
                        cb_kv.reserve_back(kv_t);
                    }
                    const uint32_t qa_at = cb_qa.get_write_ptr(), kv_at = cb_kv.get_write_ptr();
                    const RunOrder<ring, get_named_compile_time_arg_val("wraps") == 1> order(chip);
                    for (uint32_t m = 0; m < ring; ++m) {
                        wait_min(get_semaphore(arrived_sem), m + 1);
                        if (qa) {
                            take(cb_qa, qa_at, order.chip[m] * per_t, 0, q_lora_t);
                        }
                        if (num_kv > 0) {
                            take(cb_kv, kv_at, order.chip[m] * per_t, q_lora_t, kv_t);
                        }
                    }
                }
            }
            wait_min(get_semaphore(arrived_sem), row_wait);
        }
        const uint32_t full_tile_bytes = get_tile_size(CB_QA);
        if constexpr (w_t > 0) {
            // the head weights into this core's shard of idx_w_out (the same L1 address on every core): token t's
            // [w_t tiles x 32] into shard row t, from row t of each [T, 32] tile's two faces
            constexpr uint32_t kHalfWords = 32 / sizeof(uint32_t);
            for (uint32_t tok = 0; tok < tokens; ++tok) {
                for (uint32_t i = 0; i < w_t; ++i) {
                    const uint32_t src = row + (n1 + ik_t + i) * kRowTileBytes + tok * 32;
                    auto* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                    auto* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + tokens * 32);
                    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_out_addr + (tok * w_t + i) * 64);
                    for (uint32_t w = 0; w < kHalfWords; ++w) {
                        d[w] = s0[w];
                        d[kHalfWords + w] = s1[w];
                    }
                }
            }
        }
        if (num_ik > 0) {
            cb_ik.reserve_back(ik_t);
            row_tiles_to_full<tokens>(row + n1 * kRowTileBytes, cb_ik.get_write_ptr(), ik_t, full_tile_bytes);
        }
        if (num_q > 0 && !(qa_stream && pre_row == 0)) {
            cb_qa.reserve_back(q_lora_t);
            row_tiles_to_full<tokens>(row, cb_qa.get_write_ptr(), q_lora_t, full_tile_bytes);
        }
        if (num_kv > 0 && !(qa_stream && pre_row == 0)) {
            cb_kv.reserve_back(kv_t);
            row_tiles_to_full<tokens>(row + q_lora_t * kRowTileBytes, cb_kv.get_write_ptr(), kv_t, full_tile_bytes);
        }
        read_barrier();
        if (num_ik > 0) {
            cb_ik.push_back(ik_t);
        }
        if (num_q > 0 && !(qa_stream && pre_row == 0)) {
            cb_qa.push_back(q_lora_t);
        }
        if (num_kv > 0 && !(qa_stream && pre_row == 0)) {
            cb_kv.push_back(kv_t);
        }
    }

    // ---- the rest of w_q_b, a k-chunk at a time as compute frees CB_WQB ----
    if constexpr (wqb_chunks > 1) {
        if (num_q > 0) {
            const uint32_t tile_bytes = get_tile_size(CB_WQB);
            for (uint32_t c = 1; c < wqb_chunks; ++c) {
                cb_wqb.reserve_back(wqb_kc * t_q);
                uint32_t dst = cb_wqb.get_write_ptr();
                for (uint32_t k = c * wqb_kc; k < (c + 1) * wqb_kc; ++k) {
                    for (uint32_t j = 0; j < t_q; ++j) {
                        if (j < num_q) {
                            const uint32_t g = q_first + j;
                            if (g < q_tiles) {
                                noc_async_read_page(k * q_tiles + g, wqb, dst);
                            } else {
                                noc_async_read_page(k * (total_q - q_tiles) + (g - q_tiles), iwq, dst);
                            }
                        }
                        dst += tile_bytes;
                    }
                }
                read_barrier();
                cb_wqb.push_back(wqb_kc * t_q);
            }
        }
    }

    // ---- q_a's scale (multicast by the norm core, whose own compute packs it there) and, for absorb, each q_lat
    // tile's head q_nope, once the root has multicast every head's row: handed to compute as they land ----
    {
        bool scale_due = norm_core < n_cores && (num_q > 0 || (num_a > 0 && !is_norm));
        CircularBuffer cb_sq(CB_SCALE_Q);
        const auto take_scale = [&](bool wait) {
            if (scale_due) {
                auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sq_sem));
                invalidate_l1_cache();
                if (wait) {
                    wait_min(get_semaphore(sq_sem), 1);
                } else if (*sem < 1) {
                    return;
                }
                cb_sq.reserve_back(1);
                cb_sq.push_back(1);
                scale_due = false;
            }
        };
        if constexpr (absorb) {
            if (num_a > 0) {
                auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(qn_flag));
                do {
                    take_scale(false);
                    if (has_mqa && mqa.more()) {
                        mqa.next();
                    }
                    if (has_mqa) {
                        mqa.poll();
                    }
                    invalidate_l1_cache();
                } while (*flag < 1);
                const uint32_t qn_row = cb_qn_row.get_write_ptr();
                const uint32_t full_tile_bytes = get_tile_size(CB_QN);
                for (uint32_t j = 0; j < num_a; ++j) {
                    const uint32_t head = (a_first + j) / kv_lora_t;
                    cb_qn.reserve_back(nope_t);
                    row_tiles_to_full<tokens>(
                        qn_row + head * nope_t * kRowTileBytes, cb_qn.get_write_ptr(), nope_t, full_tile_bytes);
                    read_barrier();
                    cb_qn.push_back(nope_t);
                }
            }
        }
        take_scale(true);
    }
    if (has_mqa) {
        mqa.finish();
        // This step's own rows were fetched before the cache had them: the picks from cache_pos on. Their values come
        // from the kv cores (CB_KV_NEW: kv_t [T, 32] tiles, then cache_pos), into the tiles compute has made
        constexpr uint32_t kChunkRows = MqaRows<decltype(cache)>::kChunkRows;
        constexpr uint32_t kSBlocks = MqaRows<decltype(cache)>::kSBlocks;
        const uint32_t s_block = mqa_index % kSBlocks, count = mqa_picks[0];
        uint32_t r = count > tokens ? count - tokens : 0;
        bool waited = false;
        for (uint32_t n = 1; r < count; r += n) {
            n = 1;
            if (r / kChunkRows % kSBlocks != s_block) {
                continue;
            }
            const uint32_t fresh = CircularBuffer(CB_KV_NEW).get_write_ptr();
            if (!waited) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        get_semaphore(get_named_compile_time_arg_val("kv_new_flag"))),
                    1);
                cb_wait_front(CB_MQA_TILES, mqa.issued * MqaRows<decltype(cache)>::kChunkTiles);
                invalidate_l1_cache();
                waited = true;
            }
            const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fresh + kv_t * kRowTileBytes);
            // the picks are positions and pos a cache row: compared as cache rows
            const uint32_t key = mqa_picks[MqaRows<decltype(cache)>::kHeaderWords + r];
            const uint32_t cache_row = mqa.cache_row(key);
            if (cache_row < pos || cache_row >= pos + tokens) {
                continue;
            }
            constexpr uint32_t kHalf = 32, kFaceBytes = 16 * kHalf;
            const uint32_t tile_bytes = get_tile_size(CB_MQA_TILES);
            // the consecutive ones in the same face at once
            while (r + n < count && (r + n) % 16 > 0 && cache_row + n < pos + tokens &&
                   (key + n) % MqaRows<decltype(cache)>::kBlockRows > 0 &&
                   mqa_picks[MqaRows<decltype(cache)>::kHeaderWords + r + n] == key + n) {
                ++n;
            }
            const uint32_t row = r / kChunkRows / kSBlocks * kChunkRows + r % kChunkRows;  // among this core's
            uint32_t from = fresh + (cache_row - pos) * kHalf;
            uint32_t to = get_write_ptr(CB_MQA_TILES) + row / 32 * kv_t * tile_bytes + row % 32 / 16 * 2 * kFaceBytes +
                          row % 16 * kHalf;
            noc_async_read_one_packet_set_state(get_noc_addr(from), n * kHalf);
            for (uint32_t t = 0; t < kv_t; ++t) {
                noc_async_read_one_packet_with_state(from, to);
                noc_async_read_one_packet_with_state(from + tokens * kHalf, to + kFaceBytes);
                from += kRowTileBytes;
                to += tile_bytes;
            }
        }
        noc_async_read_barrier();
    }
}
