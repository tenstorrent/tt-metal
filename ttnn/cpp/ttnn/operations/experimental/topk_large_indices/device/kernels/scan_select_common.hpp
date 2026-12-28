// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Top-k of bf16 rows on the RISC-V cores alone, for architectures without the topk_xl low-level kernels.
//
// A core has four workers, its three compute RISC-Vs and the writer, and each ranks whole rows by itself: the core's
// row r goes to worker r % 4. The reader streams a row to its worker in chunks through a small ring, and the writer
// sends out the finished index rows. All of them share one L1 block, laid out below, and synchronize through
// single-writer counters in its header.
namespace scan_select {

inline constexpr uint32_t num_workers = 4;
inline constexpr uint32_t chunk_keys = 2048;
inline constexpr uint32_t chunk_bytes = chunk_keys * sizeof(uint16_t);
// Candidates a worker holds before it trims them to the best k. More room means fewer trims.
inline constexpr uint32_t cand_capacity = 8192;
inline constexpr uint32_t max_k = 2048;
// A candidate is one word, its key above the low 16 bits of its index; the rest of the index is its block of the row.
inline constexpr uint32_t index_block = 65536;
inline constexpr uint32_t max_index_blocks = 64;
inline constexpr uint32_t sentinel = 0xFFFFFFFFu;

// A long row's last chunks are scanned once before the row itself. The k-th best of any part of a row bounds the k-th
// best of the whole from below, so this starts the scan with a threshold that is already high, also when scores rise
// with position (recent keys), which would otherwise make almost every key a candidate. Four chunks reach past the
// keys a causal 5120-token chunk masks out.
inline constexpr uint32_t sample_chunks = 4;
inline constexpr uint32_t sample_min_chunks = 6;

// The whole sample is in the ring at once: finding its k-th key takes two passes over it.
inline constexpr uint32_t ring_slots = sample_chunks;

constexpr uint32_t num_sampled(uint32_t num_chunks) { return num_chunks >= sample_min_chunks ? sample_chunks : 0; }
// The row chunk streamed at position step: the sample, then the row from its start.
constexpr uint32_t chunk_at(uint32_t step, uint32_t num_chunks, uint32_t sampled) {
    return step < sampled ? num_chunks - sampled + step : step - sampled;
}

// Header words. search_len is written once by the reader; every counter has one writer and only grows.
inline constexpr uint32_t hdr_search_len = 0;
inline constexpr uint32_t hdr_produced = 4;    // [worker] chunks the reader has landed
inline constexpr uint32_t hdr_consumed = 8;    // [worker] chunks the worker has scanned
inline constexpr uint32_t hdr_out_ready = 12;  // [worker] index rows the worker has finished
inline constexpr uint32_t hdr_out_taken = 16;  // [worker] index rows the writer has sent
inline constexpr uint32_t hdr_words = 32;
inline constexpr uint32_t hdr_bytes = hdr_words * sizeof(uint32_t);

// Per-worker block, every part 64 B aligned.
inline constexpr uint32_t ring_offset = 0;
inline constexpr uint32_t cand_offset = ring_offset + ring_slots * chunk_bytes;
inline constexpr uint32_t sorted_offset = cand_offset + cand_capacity * sizeof(uint32_t);
inline constexpr uint32_t out_offset = sorted_offset + cand_capacity * sizeof(uint32_t);
inline constexpr uint32_t bucket_end_offset = out_offset + max_k * sizeof(uint32_t);
inline constexpr uint32_t block_end_offset = bucket_end_offset + 256 * sizeof(uint32_t);
inline constexpr uint32_t worker_bytes = block_end_offset + max_index_blocks * sizeof(uint32_t);

inline constexpr uint32_t block_bytes = hdr_bytes + num_workers * worker_bytes;

constexpr uint32_t worker_base(uint32_t base, uint32_t worker) { return base + hdr_bytes + worker * worker_bytes; }

}  // namespace scan_select
