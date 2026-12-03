// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_reader.cpp — BRISC0 reader for the single-pass-large Stockham FFT.
//
// PHASE 5a: in-tile Stockham stages only (stages 0..9).
//
//   For each batch row in [base_row_idx, base_row_idx + batch_per_core):
//     For each tile t in 0..NUM_TILES:
//       Load input tile (row, t) → STATE
//       For each stage s in 0..IN_TILE_STAGES:
//         Load the stage's first twiddle tile → TWIDDLE
//         Scatter STATE → EVEN/ODD (stride = 2^s, within tile)
//         Wait for compute to produce OUT0/OUT1
//         Gather OUT0/OUT1 → STATE (stride = 2^s, within tile)
//       Push SYNC → writer drains STATE tile to (row, t)
//
// Phase 5a limitation: cross-tile stages (s >= 10) are SKIPPED, so the
// output per tile = FFT_1024(input tile) instead of the full N-point
// FFT of the row.  The row-wise result is:
//     out[row, t*1024 : (t+1)*1024] = FFT_1024(in[row, t*1024 : (t+1)*1024])
// Phase 5b adds the missing cross-tile stages.
//
// Twiddle addressing: the multi-tile twiddle table is shape
// (log2_N × TILES_PER_STAGE, 1024).  For in-tile stage s the unique
// twiddle values (period 2^s <= 512) fit in the first tile of that
// stage's span, i.e. tile index (s * TILES_PER_STAGE).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;       // 1024 fp32 elements
constexpr uint32_t kTileElems = 1024u;
constexpr uint32_t kMaxInTileStages = 10u;   // log2(kTileElems)
constexpr uint32_t kScalarCutoff = 64u;

constexpr uint32_t N = get_arg(args::N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);
constexpr uint32_t LOG2_N = get_arg(args::log2_N);
constexpr uint32_t TILES_PER_STAGE = (N / 2u) / kTileElems;  // 1, 2 or 4
constexpr uint32_t IN_TILE_STAGES =
    (LOG2_N < kMaxInTileStages) ? LOG2_N : kMaxInTileStages;
constexpr uint32_t LOCAL_PAIRS = kTileElems / 2u;  // 512

void kernel_main() {
    const uint32_t base_row_idx = get_arg(args::base_row_idx);
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    const auto in_r_gen = TensorAccessor(tensor::in_r);
    const auto in_i_gen = TensorAccessor(tensor::in_i);
    const auto tw_r_gen = TensorAccessor(tensor::tw_r);
    const auto tw_i_gen = TensorAccessor(tensor::tw_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);
    DataflowBuffer cb_even_r(dfb::even_r);
    DataflowBuffer cb_even_i(dfb::even_i);
    DataflowBuffer cb_odd_r(dfb::odd_r);
    DataflowBuffer cb_odd_i(dfb::odd_i);
    DataflowBuffer cb_out0_r(dfb::out0_r);
    DataflowBuffer cb_out0_i(dfb::out0_i);
    DataflowBuffer cb_out1_r(dfb::out1_r);
    DataflowBuffer cb_out1_i(dfb::out1_i);
    // Reader binds the twiddle CB under accessor_name "tw_r"/"tw_i"
    // (see spl_program_spec.hpp reader_bindings()).  Compute binds the
    // same CBs under "twiddle_r"/"twiddle_i".  Both views alias the
    // same DataflowBufferSpec on the host; only the kernel-local name
    // differs.
    DataflowBuffer cb_tw_r(dfb::tw_r);
    DataflowBuffer cb_tw_i(dfb::tw_i);
    DataflowBuffer cb_sync(dfb::sync);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            const uint32_t page_off = t * kTileBytes;

            // ── Load tile t of this row → STATE ────────────────────────
            cb_state_r.reserve_back(1);
            cb_state_i.reserve_back(1);
            const uint32_t state_r_l1 = cb_state_r.get_write_ptr();
            const uint32_t state_i_l1 = cb_state_i.get_write_ptr();
            noc.async_read(
                in_r_gen, cb_state_r, kTileBytes, {.page_id = row, .offset_bytes = page_off}, {});
            noc.async_read(
                in_i_gen, cb_state_i, kTileBytes, {.page_id = row, .offset_bytes = page_off}, {});
            noc.async_read_barrier();
            cb_state_r.push_back(1);
            cb_state_i.push_back(1);

            volatile tt_l1_ptr float* const state_r =
                reinterpret_cast<volatile tt_l1_ptr float*>(state_r_l1);
            volatile tt_l1_ptr float* const state_i =
                reinterpret_cast<volatile tt_l1_ptr float*>(state_i_l1);

            // ── Bit-reverse load (Phase 5a: 10-bit within tile) ─────────
            // The scatter/gather pattern below implements Cooley-Tukey DIT,
            // which requires the input to be in bit-reversed order to
            // produce natural-order output.  Here we bit-reverse within
            // each 1024-element tile.  Phase 5b will extend this to a
            // full LOG2_N-bit reversal spanning NUM_TILES.
            for (uint32_t k = 0; k < kTileElems; ++k) {
                uint32_t br = 0;
                for (uint32_t b = 0; b < 10u; ++b) {
                    br = (br << 1) | ((k >> b) & 1u);
                }
                if (k < br) {
                    float tr = state_r[k];
                    state_r[k] = state_r[br];
                    state_r[br] = tr;
                    float ti = state_i[k];
                    state_i[k] = state_i[br];
                    state_i[br] = ti;
                }
            }

            // ── In-tile Stockham stages 0..IN_TILE_STAGES-1 ────────────
            for (uint32_t s = 0; s < IN_TILE_STAGES; ++s) {
                const uint32_t stride = 1u << s;
                const uint32_t group_size = stride << 1;
                const uint32_t mask = stride - 1u;
                const uint32_t num_groups = LOCAL_PAIRS / stride;

                // Twiddle for stage s: first tile of the stage's span.
                const uint32_t tw_tile = s * TILES_PER_STAGE;
                cb_tw_r.reserve_back(1);
                cb_tw_i.reserve_back(1);
                noc.async_read(tw_r_gen, cb_tw_r, kTileBytes, {.page_id = tw_tile}, {});
                noc.async_read(tw_i_gen, cb_tw_i, kTileBytes, {.page_id = tw_tile}, {});
                noc.async_read_barrier();
                cb_tw_r.push_back(1);
                cb_tw_i.push_back(1);

                // Scatter STATE → EVEN/ODD (scalar loop; batch_fft has a DMA
                // fast-path but keep Phase 5a simple — correctness first).
                cb_even_r.reserve_back(1);
                cb_even_i.reserve_back(1);
                cb_odd_r.reserve_back(1);
                cb_odd_i.reserve_back(1);
                volatile tt_l1_ptr float* const even_r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_even_r.get_write_ptr());
                volatile tt_l1_ptr float* const even_i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_even_i.get_write_ptr());
                volatile tt_l1_ptr float* const odd_r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_odd_r.get_write_ptr());
                volatile tt_l1_ptr float* const odd_i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_odd_i.get_write_ptr());
                for (uint32_t i = 0; i < LOCAL_PAIRS; ++i) {
                    const uint32_t group = i >> s;
                    const uint32_t pos = i & mask;
                    const uint32_t lo = group * group_size + pos;
                    const uint32_t hi = lo + stride;
                    even_r[i] = state_r[lo];
                    even_i[i] = state_i[lo];
                    odd_r[i] = state_r[hi];
                    odd_i[i] = state_i[hi];
                }
                cb_even_r.push_back(1);
                cb_even_i.push_back(1);
                cb_odd_r.push_back(1);
                cb_odd_i.push_back(1);

                // Gather OUT0/OUT1 → STATE.
                cb_out0_r.wait_front(1);
                cb_out0_i.wait_front(1);
                cb_out1_r.wait_front(1);
                cb_out1_i.wait_front(1);
                volatile tt_l1_ptr float* const o0r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out0_r.get_read_ptr());
                volatile tt_l1_ptr float* const o0i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out0_i.get_read_ptr());
                volatile tt_l1_ptr float* const o1r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out1_r.get_read_ptr());
                volatile tt_l1_ptr float* const o1i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out1_i.get_read_ptr());
                for (uint32_t i = 0; i < LOCAL_PAIRS; ++i) {
                    const uint32_t group = i >> s;
                    const uint32_t pos = i & mask;
                    const uint32_t lo = group * group_size + pos;
                    const uint32_t hi = lo + stride;
                    state_r[lo] = o0r[i];
                    state_i[lo] = o0i[i];
                    state_r[hi] = o1r[i];
                    state_i[hi] = o1i[i];
                }
                cb_out0_r.pop_front(1);
                cb_out0_i.pop_front(1);
                cb_out1_r.pop_front(1);
                cb_out1_i.pop_front(1);
            }

            // ── Hand STATE off to the writer for this (row, t) tile ────
            cb_sync.reserve_back(1);
            cb_sync.push_back(1);
        }
    }
    (void)kScalarCutoff;  // reserved for Phase 5b DMA-path reuse
}
