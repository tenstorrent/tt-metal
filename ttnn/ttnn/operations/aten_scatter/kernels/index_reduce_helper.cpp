// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy with a reduce (regime dest_rmw_reduce) — the helper kernel (Perf 1,
// trisc_combine): the three TRISCs as extra combiners of both data-movement RISCs' chunk streams
// (index_reduce_combine.hpp). Built once per TRISC with one of TRISC_UNPACK / TRISC_MATH / TRISC_PACK defined; helper
// h = 0 unpack, 1 math, 2 pack. No Tensix-engine work: the
// combine is RISC-V scalar code on L1.
//
// Helper h takes whichever stream's next item is published (it polls both, starting after the one it served last),
// combines the chunk's terms of the lanes it owns (owner 1 + h), finishes its lanes at a FINISH item, and acks every
// item in its program semaphore SEM_ACK + 2 h + r. It returns once both streams posted END.
//
// Helper note: no kernel_lib helper applies — the helpers run scalar loads / stores on L1 and never touch the
// unpacker, the math engine or the packer (the combine is reduce_math.hpp's float32 add on the RISC-V, bit-identical
// to the data-movement RISCs' own).

#include <cstdint>
#include <type_traits>

#include "api/compute/common.h"
#include "index_reduce_combine.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#if defined(TRISC_UNPACK)
constexpr uint32_t HELPER_ID = 0;
#elif defined(TRISC_MATH)
constexpr uint32_t HELPER_ID = 1;
#elif defined(TRISC_PACK)
constexpr uint32_t HELPER_ID = 2;
#else
#error "index_reduce_helper.cpp built for an unknown TRISC"
#endif

using namespace index_reduce;

void kernel_main() {
    static_assert(HELPER_ID < HELPERS, "every TRISC is a helper");
    {
        constexpr uint32_t dim_kind = get_compile_time_arg_val(ct::dim_kind);
        constexpr bool src_is_value = get_compile_time_arg_val(ct::src_is_value) != 0;
        constexpr uint32_t elem = get_compile_time_arg_val(ct::elem);
        constexpr uint32_t op = get_compile_time_arg_val(ct::op);
        constexpr bool include_self = get_compile_time_arg_val(ct::include_self) != 0;
        constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::face_bytes);
        constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::face_row_bytes);
        constexpr bool partial_cols = get_compile_time_arg_val(ct::partial_cols) != 0;
        constexpr uint32_t cb_sync = get_compile_time_arg_val(ct::cb_sync);
        constexpr uint32_t face_rows = face_bytes / face_row_bytes;
        constexpr uint32_t elem_bytes = face_row_bytes / face_rows;
        using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
        using R = reduce_math::Reducer<elem, op>;
        constexpr uint32_t me = 1 + HELPER_ID;

        const uint32_t rlog = get_common_arg_val<uint32_t>(common_arg::unit_rows_log2);
        const uint32_t wv = R::widen(get_common_arg_val<uint32_t>(common_arg::value_bits));
        const uint32_t lanes_per_unit = dim_kind == OUTER ? 1u : (dim_kind == ROWS ? (1u << rlog) : LANES);
        const uint32_t ring_l1 = ir_cb_l1(cb_sync);
        const uint32_t pub[2] = {ir_sem_l1(SEM_PUB + 0), ir_sem_l1(SEM_PUB + 1)};
        const uint32_t ack[2] = {ir_sem_l1(SEM_ACK + 2 * HELPER_ID + 0), ir_sem_l1(SEM_ACK + 2 * HELPER_ID + 1)};

        uint32_t items[2] = {0, 0};
        uint32_t ended = 0;  // bit r: stream r's END is consumed
        uint32_t r = 1;
        while (ended != 3u) {
            {
                MaybeDeviceZoneScope("h_wait");
                while (true) {
                    r ^= 1u;  // the other stream first
                    if (((ended >> r) & 1u) == 0 && ir_sem_read(pub[r]) > items[r]) {
                        break;
                    }
                }
            }
            ir_fence();
            invalidate_l1_cache();
            Item it;
            load_item(it, ring_l1 + (r * SLOTS + items[r] % SLOTS) * SLOT_BYTES);
            if (it.kind == ITEM_CHUNK) {
                MaybeDeviceZoneScope("h_combine");
                combine_chunk<
                    dim_kind,
                    partial_cols,
                    R,
                    include_self,
                    src_is_value,
                    face_bytes,
                    face_row_bytes,
                    elem_t>(it, me, wv, rlog);
            } else if (it.kind == ITEM_FINISH) {
                MaybeDeviceZoneScope("h_finish");
                finish_block<dim_kind, partial_cols, R, include_self, elem_t>(it, me, lanes_per_unit);
            } else {
                ended |= 1u << r;
            }
            ++items[r];
            ir_sem_post(ack[r], items[r]);  // this helper's stores reach L1 before its ack
        }
    }
}
