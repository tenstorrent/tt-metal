// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy writer, regime `row_shuffle` (row_shuffle_common.hpp). Runs on BRISC / NoC1. Per kernel unit of
// this core: output chunk j goes to its 16-row half of DRAM page dst_page0 + j * dst_mat_pages — as face writes per
// face column (halves = 2: one unit per core, the compute pushes face columns on their own; or a q-split unit, one face
// column), else one chunk write. With WS = 2 (4-byte dtypes, Perf 2) each output face goes out in two row pieces, piece
// r as soon as the compute has packed the source faces it needs (output face row k = source face k), so the writes
// follow the packer inside a face column. A unit whose output tiles have a padding half (the head merge with A % 32 ==
// 16) first writes that half from a zeroed local buffer (zeroed once from MEM_ZEROS), before it waits on the compute
// (Perf 2 measured: issuing them after the first data half, or from the reader behind its reads, was slower, +0.6..2.5
// us).
//
// Partial B (perf_experiments/rs_partial): a unit of the last B block writes only its jb = B - 16 (B16 - 1) output
// chunks (j >= jb do not exist; their cb_out faces hold shuffled src tile padding and are never written); its zero
// halves follow the same bound.
//
// Compile-time args: [cb_out, cb_zero, face_bytes, halves, tile_bytes, has_zero, nq, ws, dst accessor args].
// Common args: [dst_addr, geometry]. Raw dataflow, no kernel_lib helper: runtime page offsets per write.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "row_shuffle_common.hpp"
#include "aten_strided_copy_args.hpp"

void kernel_main() {
    namespace ct = aten_strided_copy::shuffle_writer_ct;
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(ct::CB_ZERO);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t halves = get_compile_time_arg_val(ct::HALVES);  // 2: two face-column pushes per unit
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr bool has_zero = get_compile_time_arg_val(ct::HAS_ZERO) != 0;  // some unit writes a padding half
    constexpr uint32_t NQ = get_compile_time_arg_val(ct::NQ);
    constexpr uint32_t WS = get_compile_time_arg_val(ct::WS);  // write pieces per output face (1 = whole)
    constexpr auto dst_args = TensorAccessorArgs<ct::COUNT>();
    constexpr uint32_t NK = row_shuffle::NK;
    constexpr uint32_t chunk_bytes = 2 * face_bytes;
    constexpr uint32_t write_bytes = (halves == 2 || NQ == 1) ? face_bytes : chunk_bytes;
    constexpr uint32_t half_pages = NQ * NK / halves;  // cb_out pages (faces) per face column / unit
    constexpr uint32_t zero_bytes = NQ == 2 ? chunk_bytes : face_bytes;
    constexpr uint32_t piece_bytes = write_bytes / WS;
    static_assert(WS == 1 || write_bytes == face_bytes, "row pieces need face-pitch output (split_push / q-split)");

    namespace common_rt = aten_strided_copy::shuffle_common;  // common runtime-arg slots
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(common_rt::ADDR);
    const row_shuffle::Geometry g =
        row_shuffle::load(reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(common_rt::GEOMETRY)));
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);
    const uint32_t i = row_shuffle::core_index(g);
    const uint32_t n_units = row_shuffle::core_units(g, i);

    uint32_t zbuf = 0;
    if constexpr (has_zero) {
        MaybeDeviceZoneScope("wr_zero");  // the zero half-tile source, once
        zbuf = get_write_ptr(cb_zero);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < chunk_bytes; o += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, zbuf + o, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }

    for (uint32_t m = 0; m < n_units; ++m) {
        uint32_t q0;
        const row_shuffle::Unit x = row_shuffle::unit_of<NQ>(g, i + m * g.n_cores, q0);
        const uint32_t dst_off = x.dst_half * chunk_bytes + q0 * face_bytes;
        if constexpr (has_zero) {
            if (x.zero) {
                const uint32_t zero_off = (1 - x.dst_half) * chunk_bytes + q0 * face_bytes;
                uint32_t page = x.dst_page0;
                for (uint32_t j = 0; j < x.jb; ++j) {
                    noc_async_write<tile_bytes>(zbuf, dst.get_noc_addr(page, zero_off), zero_bytes);
                    page += g.dst_mat_pages;
                }
            }
        }
        for (uint32_t h = 0; h < halves; ++h) {
            // WS pieces per output face (rows 16 r / WS ..), laid piece-major ([r][j]) and pushed piece by piece: the
            // waits are cumulative, one pop after the last piece
            uint32_t l1_half = 0;
            for (uint32_t r = 0; r < WS; ++r) {
                {
                    MaybeDeviceZoneScope("wr_wait");  // starved: the compute has not pushed this piece / half / unit
                    cb_wait_front(cb_out, (r + 1) * (half_pages / WS));
                }
                MaybeDeviceZoneScope("wr_write");  // the piece's writes issued
                if (r == 0) {
                    l1_half = get_read_ptr(cb_out);
                }
                uint32_t l1 = l1_half + r * (half_pages / WS) * face_bytes;
                uint32_t page = x.dst_page0;
                const uint32_t off = dst_off + h * face_bytes + r * piece_bytes;
                for (uint32_t j = 0; j < x.jb; ++j) {
                    noc_async_write<tile_bytes>(l1, dst.get_noc_addr(page, off), piece_bytes);
                    l1 += piece_bytes;
                    page += g.dst_mat_pages;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, half_pages);
        }
    }
    {
        MaybeDeviceZoneScope("wr_barrier");
        noc_async_write_barrier();
    }
}
