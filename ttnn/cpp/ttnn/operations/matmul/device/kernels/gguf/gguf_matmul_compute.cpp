// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute kernel of the GGUF decode matmul: per K tile, the pack thread decodes the weight tile in DEST while the math
// thread multiplies the one before (gguf_decode_pipeline.hpp). Args: gguf_matmul_program_factory.cpp.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/dest_srca_mm.h"
#include "api/compute/experimental/gguf_decode.h"
#include "gguf_decode_pipeline.hpp"
#include "gguf_matmul_compute_common.hpp"

void kernel_main() {
    using namespace ckernel;
    constexpr uint32_t whole = 0, finish = 3;  // Role
    constexpr uint32_t fmt = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    constexpr uint32_t in0_rows = get_compile_time_arg_val(3);
    constexpr uint32_t k_first = get_compile_time_arg_val(4);
    constexpr uint32_t cb_page = tt::CBIndex::c_0, cb_in0 = tt::CBIndex::c_1, cb_out = gguf_matmul::cb_out;
    constexpr gguf_pipeline::LookupSplit split{
        GGUF_LOOKUP_PARTS,
        GGUF_READER_PARTS,
        GGUF_WRITER_PARTS,
        GGUF_MATH_PARTS,
        GGUF_UNPACK_PARTS,
        GGUF_EXPANDED != 0};
    const uint32_t segments = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_page, cb_in0, cb_out);
    gguf_pipeline::decode_matmul_init<fmt, in0_rows>(cb_in0, cb_page);
    gguf_decode_overlap_init();
    gguf_pipeline::CodebookLookups<fmt, split> lookups;
    lookups.start([&]() {
        uint32_t pages = 0;
        for (uint32_t s = 0; s < segments; s++) {
            if (get_arg_val<uint32_t>(3 + 3 * s) != finish) {
                pages += get_arg_val<uint32_t>(2 + 3 * s) - get_arg_val<uint32_t>(1 + 3 * s);
            }
        }
        return pages;
    });

    uint32_t in0_ready = 0;
    for (uint32_t s = 0; s < segments; s++) {
        const uint32_t k0 = get_arg_val<uint32_t>(1 + 3 * s);
        const uint32_t k1 = get_arg_val<uint32_t>(2 + 3 * s);
        const uint32_t role = get_arg_val<uint32_t>(3 + 3 * s);
        if (role == finish) {
            // k0 is the count of the other cores' partials. Finishes come last.
            dest_srca_mm_uninit();
            gguf_matmul::finish_segment(k0);
            continue;
        }

        tile_regs_acquire();
        gguf_pipeline::decode_matmul<fmt, in0_rows, k_tiles, chunk, k_first>(
            cb_page, cb_in0, k0, k1, lookups, in0_ready);
        gguf_matmul::pack_segment(role == whole);
    }
    dest_srca_mm_uninit();
}
