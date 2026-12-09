// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy reader, regime `row_shuffle` (row_shuffle_common.hpp). Runs on NCRISC / NoC0. Per kernel unit of
// this core: reserve its cb_in pages (a page = one 16 x 16 face), issue its DRAM reads — each push batch under its own
// NoC transaction id — then push each batch as it lands, so the compute starts on the first faces while the rest are on
// the wire. cb_in holds two units when the core has more than one: unit u + 1's reads overlap unit u's compute.
//   ORDER 0, NQ 2 (chunk-major): 16 chunk reads (a chunk = one 16-row tile half = 2 faces, contiguous in its page),
//       cb_in laid [k][q].
//   ORDER 1, NQ 2 (face-column-major; Perf 2, one unit per core, 4-byte dtypes): 32 face reads — face column 0 of all
//       16 chunks, then face column 1, whose NoC addresses are face column 0's + one face — cb_in laid [q][k]. The
//       compute packs (and the writer drains) face column 0 while face column 1 is still on the wire: the per-core
//       read -> shuffle -> write chain becomes a two-stage pipeline (Qwen3 prefill head split f32 6.84 -> 6.25 us).
//   NQ 1 (q-split units): the unit's 16 faces of its face column.
// Perf 2 measured and rejected (perf_experiments/rs_overlap): face-granular reads on bfloat16 (512-B reads land slower
// and cost a transaction each: +10-17 %) and on cores with several units (Qwen3 prefill of 512 tokens f32 +7 %).
//
// Partial A (perf_experiments/rs_partial): with partial_a (A % 16 != 0) a unit of the last A block has ka < 16 source
// chunks; the slots of chunks k >= ka (pages past the tensor) are filled from MEM_ZEROS (local NoC reads, under the
// same push batch's transaction id) instead of read from DRAM, so the shuffle writes +0 into those output padding rows.
//
// Compile-time args: [cb_in, face_bytes, push_pages (faces), tile_bytes, order, nq, page_faces, partial_a,
// src accessor args].
// Common args: [src_addr, geometry]. Raw dataflow, no kernel_lib helper: one runtime-addressed read per chunk / face at
// a runtime page offset, trid-batched.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "row_shuffle_common.hpp"
#include "aten_strided_copy_args.hpp"

void kernel_main() {
    namespace ct = aten_strided_copy::shuffle_reader_ct;
    constexpr uint32_t cb_in = get_compile_time_arg_val(ct::CB_IN);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t push_pages = get_compile_time_arg_val(ct::PUSH_PAGES);  // pages (faces) per push
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);  // the DRAM page
    constexpr uint32_t ORDER = get_compile_time_arg_val(ct::ORDER);
    constexpr uint32_t NQ = get_compile_time_arg_val(ct::NQ);
    // faces per cb_in page: 4 on every dtype since Perf 3 (whole 32 x 32 pages, one raw unpack per DEST batch; the host
    // still passes it); the reads and their L1 placement do not depend on it, only the reserve / push counts are in
    // pages
    constexpr uint32_t page_faces = get_compile_time_arg_val(ct::PAGE_FACES);
    constexpr bool partial_a = get_compile_time_arg_val(ct::PARTIAL_A) != 0;  // some unit has chunks past the tensor
    constexpr auto src_args = TensorAccessorArgs<ct::COUNT>();
    constexpr uint32_t NK = row_shuffle::NK;
    constexpr uint32_t chunk_bytes = 2 * face_bytes;
    constexpr uint32_t unit_pages = NQ * NK;
    constexpr uint32_t num_pushes = unit_pages / push_pages;
    static_assert(unit_pages % push_pages == 0 && num_pushes <= NOC_MAX_TRANSACTION_ID);
    static_assert(push_pages % page_faces == 0);
    constexpr bool chunk_reads = NQ == 2 && ORDER == 0;
    constexpr bool face_major = NQ == 2 && ORDER == 1;  // face column 1 reuses face column 0's addresses
    constexpr uint32_t reads_per_push = chunk_reads ? push_pages / 2 : push_pages;

    namespace common_rt = aten_strided_copy::shuffle_common;  // common runtime-arg slots
    const uint32_t src_addr = get_common_arg_val<uint32_t>(common_rt::ADDR);
    const row_shuffle::Geometry g =
        row_shuffle::load(reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(common_rt::GEOMETRY)));
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);
    const uint32_t i = row_shuffle::core_index(g);
    const uint32_t n_units = row_shuffle::core_units(g, i);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    for (uint32_t m = 0; m < n_units; ++m) {
        uint32_t q0;
        const row_shuffle::Unit x = row_shuffle::unit_of<NQ>(g, i + m * g.n_cores, q0);
        const uint32_t src_off = x.src_half * chunk_bytes + q0 * face_bytes;
        cb_reserve_back(cb_in, unit_pages / page_faces);
        const uint32_t base = get_write_ptr(cb_in);
        uint64_t addr[face_major ? NK : 1];
        {
            MaybeDeviceZoneScope("rd_issue");  // the unit's reads, one transaction id per push batch
            uint32_t p = 0;                    // read index within the unit
            for (uint32_t b = 0; b < num_pushes; ++b) {
                noc_async_read_set_trid(1 + b);
                for (uint32_t c = 0; c < reads_per_push; ++c, ++p) {
                    if constexpr (partial_a) {
                        const uint32_t k = face_major ? (p < NK ? p : p - NK) : p;  // source chunk of read p
                        if (k >= x.ka) {                                            // past the tensor: a zero slot
                            constexpr uint32_t bytes = chunk_reads ? chunk_bytes : face_bytes;
                            const uint32_t slot = base + p * bytes;
                            for (uint32_t o = 0; o < bytes; o += MEM_ZEROS_SIZE) {
                                noc_async_read<MEM_ZEROS_SIZE>(zeros, slot + o, MEM_ZEROS_SIZE);
                            }
                            continue;
                        }
                    }
                    if constexpr (chunk_reads) {
                        noc_async_read<tile_bytes>(
                            src.get_noc_addr(x.src_page0 + p * g.src_mat_pages, src_off),
                            base + p * chunk_bytes,
                            chunk_bytes);
                    } else if constexpr (face_major) {
                        uint64_t a;
                        if (p < NK) {
                            a = src.get_noc_addr(x.src_page0 + p * g.src_mat_pages, src_off);
                            addr[p] = a;
                        } else {
                            a = addr[p - NK] + face_bytes;
                        }
                        noc_async_read<tile_bytes>(a, base + p * face_bytes, face_bytes);
                    } else {  // q-split: the unit's face column
                        noc_async_read<tile_bytes>(
                            src.get_noc_addr(x.src_page0 + p * g.src_mat_pages, src_off),
                            base + p * face_bytes,
                            face_bytes);
                    }
                }
            }
            noc_async_read_set_trid(0);
        }
        {
            MaybeDeviceZoneScope("rd_wait");  // each batch pushed as it lands
            for (uint32_t b = 0; b < num_pushes; ++b) {
                noc_async_read_barrier_with_trid(1 + b);
                cb_push_back(cb_in, push_pages / page_faces);
            }
        }
    }
}
