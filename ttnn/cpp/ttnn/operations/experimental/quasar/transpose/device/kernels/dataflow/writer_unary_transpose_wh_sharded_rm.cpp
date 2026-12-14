// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 conversion (in place; this kernel is transpose-owned). The device-side NoC + local-copy
// logic is unchanged; only the resource bindings move to the Metal 2.0 namespaces (dfb::/args::).
// Only instantiated on the staging path (ht>8, or always on Quasar): cb_src (dfb::cb_src) is the
// compute kernel's tile-staging output; the output shard is written by L1 address obtained from
// tensor::output (a local TensorAccessor over the resident shard), not a borrowed self-loop CB.
// The Ht>8 guard is preserved verbatim off Quasar (always true there, since the factory only builds this
// kernel when ht>8). Quasar always stages, so it always copies.
//
// Quasar copies each row with the plain NoC write by default. USE_IDMA_COPY_ROWS (set by the factory when
// TT_METAL_QSR_TRANSPOSE_IDMA is set) selects the iDMA row copy instead; ttsim does not model iDMA or the RoCC address
// generator it uses.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#if defined(ARCH_QUASAR) && defined(USE_IDMA_COPY_ROWS)
#include "experimental/idma_copy_rows.h"
#endif

// get_arg lives in `namespace experimental` and is normally found via ADL on the args:: accessor
// type. The CoreLocalMem/UnicastEndpoint NoC-with-state includes this kernel pulls in change the
// lookup context enough that ADL doesn't resolve it here, so bring the overload set in explicitly.
using experimental::get_arg;

void kernel_main() {
    constexpr uint32_t num_hw_blocks_per_core = get_arg(args::num_hw_blocks_per_core);
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t W_per_tile = get_arg(args::W_per_tile);
    constexpr uint32_t W_per_tile_last = get_arg(args::W_per_tile_last);
    constexpr uint32_t H_size_bytes = get_arg(args::H_size_bytes);
    constexpr uint32_t l1_read_offset_bytes = get_arg(args::l1_read_offset_bytes);

    const uint32_t stick_size_bytes = H_size_bytes;

    DataflowBuffer cb_src(dfb::cb_src);

    // Local output-shard base L1 address from the resident output TensorAccessor (no borrowed self-loop CB).
    const auto s = TensorAccessor(tensor::output);
    uint32_t dst_addr = noc_address_backend::extract_local_address(s.get_noc_addr(0));

#ifdef ARCH_QUASAR
    // Each output row sits at the shard buffer's aligned page size, which is wider than stick_size_bytes when a row
    // isn't a multiple of the buffer alignment. The Quasar row copies write at that pitch.
    constexpr uint32_t output_row_pitch_bytes = get_arg(args::output_row_pitch_bytes);
#endif

#if defined(ARCH_QUASAR) && defined(USE_IDMA_COPY_ROWS)
    // Copy the valid H datums of each padded row (l1_read_offset_bytes apart) into the output shard.
    for (uint32_t n = 0; n < num_hw_blocks_per_core; n++) {
        for (uint32_t w = 0; w < Wt; ++w) {
            cb_src.wait_front(Ht);
            uint32_t W_curr = w == Wt - 1 ? W_per_tile_last : W_per_tile;
            experimental::idma_copy_rows_strided(
                cb_src.get_read_ptr(),
                l1_read_offset_bytes,
                dst_addr,
                output_row_pitch_bytes,
                stick_size_bytes,
                W_curr);
            dst_addr += W_curr * output_row_pitch_bytes;
            cb_src.pop_front(Ht);
        }
    }
#else
    Noc noc;
#ifdef ARCH_QUASAR
    constexpr bool copy_rows = true;  // Quasar has no narrow-row pack and always stages
    const uint32_t dst_row_pitch_bytes = output_row_pitch_bytes;
#else
    constexpr bool copy_rows = Ht > 8;  // temporary fix until pack_untilze is fully fixed
    const uint32_t dst_row_pitch_bytes = stick_size_bytes;
#endif
    if constexpr (copy_rows) {
        noc.set_async_write_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
            UnicastEndpoint{},
            stick_size_bytes,
            {.noc_x = (uint32_t)my_x[noc.get_noc_id()], .noc_y = (uint32_t)my_y[noc.get_noc_id()], .addr = dst_addr});

        for (uint32_t n = 0; n < num_hw_blocks_per_core; n++) {
            for (uint32_t w = 0; w < Wt; ++w) {
                cb_src.wait_front(Ht);
                uint32_t W_curr = w == Wt - 1 ? W_per_tile_last : W_per_tile;
                for (uint32_t w_datum = 0; w_datum < W_curr; ++w_datum) {
                    noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        cb_src,
                        UnicastEndpoint{},
                        stick_size_bytes,
                        {.offset_bytes = w_datum * l1_read_offset_bytes},
                        {.noc_x = (uint32_t)my_x[noc.get_noc_id()],
                         .noc_y = (uint32_t)my_y[noc.get_noc_id()],
                         .addr = dst_addr});
                    dst_addr += dst_row_pitch_bytes;
                }
                noc.async_writes_flushed();
                cb_src.pop_front(Ht);
            }
        }
        noc.async_write_barrier();
    }
#endif
}
