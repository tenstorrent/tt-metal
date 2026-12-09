// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm split-K roles (regime bf16_splitk_combine, Refinement 5), shared by the reader, writer and compute kernels,
// and the A multicast's panel slice cut (writer and compute).
// A core's role is a runtime arg; the host mirrors these values (aten_mm_program_descriptor.py, K_SLICE_*).
//
//   K_SLICE_WHOLE  no split: the core's K range is the whole K; it downcasts and stores its block(s).
//   K_SLICE_ROOT   the block's last (shortest) K slice: its reader waits for the Gk - 1 peers' fp32 partials in
//                  cb_partial_gather, its compute folds them onto its own partial, downcasts, and its writer stores.
//   K_SLICE_PEER   any other K slice: its compute pushes its fp32 partial (cb_partial_acc) to its writer, which
//                  writes it into the root's gather slot and increments the root's semaphore.

#pragma once

#include <cstdint>

namespace aten_mm {

constexpr uint32_t K_SLICE_WHOLE = 0;
constexpr uint32_t K_SLICE_ROOT = 1;
constexpr uint32_t K_SLICE_PEER = 2;

// The A multicast's panel slices (shared by the writer, which multicasts them, and the compute kernel, which
// transposes them on the injector): `num_slices` slices of whole K windows, slice s = windows
// [first_window(s), first_window(s + 1)) of the core's `num_k_chunks` (empty when num_k_chunks < num_slices).
// num_slices = 0: no multicast (never called; the template keeps the division out of that build).
template <uint32_t num_slices>
inline uint32_t a_slice_first_window(uint32_t slice, uint32_t num_k_chunks) {
    if constexpr (num_slices == 0) {
        return 0;
    } else {
        return slice * num_k_chunks / num_slices;
    }
}

// read_a_panel (2D map, Refinement 7b): whether the A injector's READER reads A panel slice `slice` on NoC0 (and hands
// it to the writer with a cb_a_landed token) rather than the writer on NoC1. split: 0 = the writer reads every slice,
// 1 = the reader reads every slice, 2 = the reader the even slices, the writer the odd ones (both NoCs carry A).
template <uint32_t split>
inline bool a_reader_reads_slice(uint32_t slice) {
    return split == 1 || (split == 2 && slice % 2 == 0);
}

}  // namespace aten_mm
