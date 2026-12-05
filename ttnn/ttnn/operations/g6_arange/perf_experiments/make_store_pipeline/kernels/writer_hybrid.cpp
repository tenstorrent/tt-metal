// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// make_store_pipeline RECOMMENDED kernel ("hybrid"): g6_arange writer with the make/store overlap.
//
// TILE  (block ring): make block_units units into ring slot (block % depth), issue their 64-B
//       face-row writes, move on. Slot reuse waits only for THAT slot's writes to have left L1
//       (per-slot checkpoint of the NIU nonposted-write-sent counter), not for all writes like
//       noc_async_writes_flushed() does, so up to depth-1 blocks stay in flight while making.
// ROW_MAJOR (poll): all 110 cores write ONE DRAM bank (the rank-1 RM output is one page), so
//       packet injection is back-pressured and a blocking noc_async_write stalls BRISC in its
//       cmd-buf-ready spin. Make unit by unit and issue a run (>= min_run_units, <= one 16-KB
//       packet, never past a slot end) ONLY when the write cmd buf is idle; block only on ring
//       full / tail.
// Raw NoC calls bypassed: no kernel_lib helper; noc_async_writes_flushed() replaced by the
// noc_nonposted_writes_checkpoint / noc_nonposted_writes_sent_since pair (partial flush), and
// noc_cmd_buf_ready(noc_index, write_cmd_buf) is polled to issue without stalling.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STORE_TILE = 0;
constexpr uint32_t ENCODE_FLOAT32 = 0;

inline uint32_t encode_float32(int64_t v) {
    if (v == 0) {
        return 0u;
    }
    const uint32_t sign = v < 0 ? 1u : 0u;
    uint64_t m = sign ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    int32_t e = 63 - __builtin_clzll(m);
    uint32_t mant;
    if (e <= 23) {
        mant = (uint32_t)(m << (23 - e));
    } else {
        const uint32_t sh = (uint32_t)(e - 23);
        uint64_t mm = m >> sh;
        const uint64_t rem = m & ((((uint64_t)1) << sh) - 1);
        const uint64_t half = ((uint64_t)1) << (sh - 1);
        if (rem > half || (rem == half && (mm & 1))) {
            mm += 1;
        }
        if (mm == (((uint64_t)1) << 24)) {
            mm >>= 1;
            e += 1;
        }
        mant = (uint32_t)mm;
    }
    return (sign << 31) | ((uint32_t)(e + 127) << 23) | (mant & 0x7FFFFFu);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_value_staging = get_compile_time_arg_val(0);
    constexpr uint32_t unit_elems = get_compile_time_arg_val(1);
    constexpr uint32_t block_units = get_compile_time_arg_val(2);
    constexpr uint32_t staging_depth = get_compile_time_arg_val(3);
    constexpr uint32_t store_mapping = get_compile_time_arg_val(4);
    constexpr uint32_t value_encoding = get_compile_time_arg_val(5);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t min_run_units = get_compile_time_arg_val(8);  // RM: smallest opportunistic run
    constexpr auto out_args = TensorAccessorArgs<9>();
    static_assert(elem_bytes == sizeof(uint32_t), "staging words are 32-bit");
    static_assert(staging_depth >= 1 && staging_depth <= 32, "ring depth");

    constexpr uint32_t faces_per_tile = 4;
    constexpr uint32_t unit_bytes = unit_elems * elem_bytes;
    constexpr uint32_t half_unit_bytes = unit_bytes / 2;
    constexpr uint32_t slot_bytes = block_units * unit_bytes;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint64_t start = ((uint64_t)get_common_arg_val<uint32_t>(2) << 32) | get_common_arg_val<uint32_t>(1);
    const uint64_t step = ((uint64_t)get_common_arg_val<uint32_t>(4) << 32) | get_common_arg_val<uint32_t>(3);
    const uint32_t num_elems = get_common_arg_val<uint32_t>(5);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t units_this_core = get_arg_val<uint32_t>(1);

    const uint32_t page_bytes = store_mapping == STORE_TILE ? face_bytes * faces_per_tile : num_elems * elem_bytes;
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    const uint32_t staging_base = get_write_ptr(cb_value_staging);
    uint32_t ckpt[staging_depth];
    uint64_t v = start + (uint64_t)first_unit * (uint64_t)unit_elems * step;

    if constexpr (store_mapping == STORE_TILE) {
        const uint32_t num_blocks = (units_this_core + block_units - 1) / block_units;
        uint32_t unit0 = first_unit;
        uint32_t slot = 0;
        for (uint32_t block = 0; block < num_blocks; ++block) {
            const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                            ? (units_this_core - block * block_units)
                                            : block_units;
            const uint32_t slot_addr = staging_base + slot * slot_bytes;
            const uint32_t block_elems = this_units * unit_elems;
            if (block >= staging_depth) {
                while (!noc_nonposted_writes_sent_since(noc_index, ckpt[slot])) {
                }
            }
            volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            for (uint32_t k = 0; k < block_elems; ++k) {
                if constexpr (value_encoding == ENCODE_FLOAT32) {
                    words[k] = encode_float32((int64_t)v);
                } else {
                    words[k] = (uint32_t)v;
                }
                v += step;
            }
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = slot_addr + j * unit_bytes;
                const uint32_t page = unit0 + j;
                noc_async_write(src, out.get_noc_addr(page, 0), half_unit_bytes);
                noc_async_write(src + half_unit_bytes, out.get_noc_addr(page, face_bytes), half_unit_bytes);
            }
            ckpt[slot] = noc_nonposted_writes_checkpoint(noc_index);
            unit0 += this_units;
            slot = (slot + 1 == staging_depth) ? 0 : slot + 1;
        }
    } else {
        constexpr uint32_t max_run_units = NOC_MAX_BURST_SIZE / unit_bytes;  // one packet per write
        // bytes of this core's range that are real (the last core's last unit may be partial)
        const uint32_t core_end_bytes = (num_elems - first_unit * unit_elems) * elem_bytes;
        uint32_t issued = 0;  // units (relative to first_unit) issued; a run never crosses a slot end
        auto slot_end = [&](uint32_t u) { return (u / block_units + 1) * block_units; };
        auto issue_run = [&](uint32_t upto) {
            const uint32_t slot_i = (issued / block_units) % staging_depth;
            const uint32_t src = staging_base + slot_i * slot_bytes + (issued % block_units) * unit_bytes;
            uint32_t n = upto - issued;
            if (n > max_run_units) {
                n = max_run_units;
            }
            const uint32_t off = issued * unit_bytes;
            uint32_t bytes = n * unit_bytes;
            if (off + bytes > core_end_bytes) {
                bytes = core_end_bytes - off;
            }
            noc_async_write(src, out.get_noc_addr(0, first_unit * unit_bytes + off), bytes);
            issued += n;
            if (issued % block_units == 0 || issued == units_this_core) {
                ckpt[((issued - 1) / block_units) % staging_depth] = noc_nonposted_writes_checkpoint(noc_index);
            }
        };
        for (uint32_t u = 0; u < units_this_core; ++u) {
            const uint32_t pos = u % block_units;
            const uint32_t blk = u / block_units;
            const uint32_t slot_i = blk % staging_depth;
            if (pos == 0 && blk >= staging_depth) {
                // slot reuse: every unit of block blk-depth must be issued and sent
                const uint32_t need = (blk - staging_depth + 1) * block_units;
                while (issued < need) {
                    const uint32_t se = slot_end(issued);
                    issue_run(se < u ? se : u);
                }
                while (!noc_nonposted_writes_sent_since(noc_index, ckpt[slot_i])) {
                }
            }
            volatile tt_l1_ptr uint32_t* words =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging_base + slot_i * slot_bytes + pos * unit_bytes);
            for (uint32_t k = 0; k < unit_elems; ++k) {
                if constexpr (value_encoding == ENCODE_FLOAT32) {
                    words[k] = encode_float32((int64_t)v);
                } else {
                    words[k] = (uint32_t)v;
                }
                v += step;
            }
            const uint32_t made = u + 1;
            while (issued < made && noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
                const uint32_t se = slot_end(issued);
                const uint32_t upto = se < made ? se : made;
                if (upto - issued < min_run_units && upto != se) {
                    break;
                }
                issue_run(upto);
            }
        }
        while (issued < units_this_core) {
            const uint32_t se = slot_end(issued);
            issue_run(se < units_this_core ? se : units_this_core);
        }
    }
    noc_async_write_barrier();
}
