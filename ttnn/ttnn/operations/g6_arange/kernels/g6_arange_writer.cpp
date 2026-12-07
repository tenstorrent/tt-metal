// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_arange — the op's only kernel source, run on BOTH data-movement RISCs of each used core:
// BRISC (NoC1) on the first contiguous half of the core's unit range, NCRISC (NoC0) on the second
// half (CT arg staging_slot_base keeps their staging slots apart). No compute kernel
// (op_design.md: R-ENGINE rejected — no per-element iota primitive in the compute API;
// kernel_lib fill_l1_range writes one constant, not a ramp). Values are made by plain
// 32-bit stores into cb_value_staging (raw L1 scratch, same-thread producer/consumer, no
// CB handshake) and stored with async NoC writes; one barrier at the end.
//
// Element width is a CT arg: 4 B (float32, uint32, int32) or 2 B (bfloat16, uint16) — Refinement 2.
// Schedule per RISC:
//   for block: make_values (float32: incremental exact-run encode, else int64 RNE per element;
//                           bfloat16: exact bf16 run, else binary32 run + per-element bf16 RNE, else
//                           int64 -> binary32 RNE -> bf16 RNE (stock's double rounding);
//                           uint32/int32/uint16: wrapping ramp stored at element width) into slot block % depth
//              store_issue (TILE: two face-row writes (16 elements each) per unit on two cmd bufs;
//                           RM: one run per block, cut at page boundaries — one page interleaved,
//                           one shard width per page when the output is sharded)
//   drain_writes (noc_async_write_barrier)
//
// HELPER BYPASS (Perf 1, measured — do not "fix" back to noc_async_write): the TILE store programs
// the NoC command buffers directly so the two face-row writes of a unit go out on two command
// buffers (write_cmd_buf + write_reg_cmd_buf) instead of serializing on write_cmd_buf, which is all
// noc_async_write / noc_async_write_one_packet_with_state can drive. Whole op, f32 TILE
// (0, 1<<20, 1): 37977 ns -> 33716 ns; u32 TILE same shape: 37279 -> 33767 ns; see changelog Perf 1
// (perf_experiments/tile_store_issue). write_reg_cmd_buf is fully reprogrammed by every inline
// write and by noc_init, so leaving it in write state is safe; the nonposted write counters are
// bumped once per block, so noc_async_writes_flushed / noc_async_write_barrier stay valid.
// Dedicated-NoC mode only (static_assert below).
//
// Zones (DeviceZoneScopedN, compiled out unless the device profiler is on — keep them):
//   slot_flush_wait, make_values, store_issue, drain_writes.

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STORE_TILE = 0;
constexpr uint32_t ENCODE_FLOAT32 = 0;
constexpr uint32_t ENCODE_INT32 = 1;     // uint32 / int32: low 32 bits of the int64 ramp
constexpr uint32_t ENCODE_BFLOAT16 = 2;  // RNE(RNE_binary32(v)) — what ttnn.arange makes
constexpr uint32_t ENCODE_UINT16 = 3;    // low 16 bits of the int64 ramp

// One round-to-nearest-even int64 -> binary32 (integer-only; +0.0 for 0).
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

// Round-to-nearest-even of binary32 bits to bfloat16 bits (finite values only: the ramp never makes inf/NaN).
FORCE_INLINE uint32_t rne_bf16(uint32_t b) { return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16; }

inline uint32_t clz64(uint64_t m) {
    const uint32_t hi = (uint32_t)(m >> 32);
    return hi ? (uint32_t)__builtin_clz(hi) : 32u + (uint32_t)__builtin_clz((uint32_t)m);
}

// [va..vb]: first/last values of a monotone run (>= 2 values) of the ramp, |step| = astep with
// ctz(astep) = tz_step. True iff every value of the run is nonzero, of one sign and one exponent, and
// exactly representable in binary32; then bits(value k) = bits0 + k * delta (mod 2^32), which is the
// RNE encode of each value (exact values need no rounding). Otherwise the caller falls back to
// encode_float32 per element. (va and step both multiples of the ulp 2^(e-23) => all values exact.)
// MB = mantissa bits of the target format: 23 (binary32) or 7 (bfloat16, bits in the low 16).
template <uint32_t MB>
inline bool linear_run(
    int64_t va, int64_t vb, uint64_t astep, uint32_t tz_step, bool step_neg, uint32_t& bits0, uint32_t& delta) {
    if (va == 0 || vb == 0 || ((va ^ vb) < 0)) {
        return false;
    }
    const bool neg = va < 0;
    const uint64_t ma = neg ? (uint64_t)0 - (uint64_t)va : (uint64_t)va;
    const uint64_t mb = neg ? (uint64_t)0 - (uint64_t)vb : (uint64_t)vb;
    const uint32_t e = 63u - clz64(ma);
    if ((ma ^ mb) >= ma || (ma ^ mb) >= mb) {  // exponent crossing inside the run
        return false;
    }
    uint32_t mant, dm;
    if (e <= MB) {
        mant = (uint32_t)ma << (MB - e);
        dm = (uint32_t)astep << (MB - e);  // run span < 2^e  ->  dm < 2^MB
    } else {
        const uint32_t sh = e - MB;
        if (tz_step < sh || (ma & ((((uint64_t)1) << sh) - 1)) != 0) {
            return false;  // some value needs rounding -> general path
        }
        mant = (uint32_t)(ma >> sh);
        dm = (uint32_t)(astep >> sh);
    }
    bits0 = ((uint32_t)neg << (MB + 8)) | ((e + 127u) << MB) | (mant & ((1u << MB) - 1u));
    delta = (neg == step_neg) ? dm : (uint32_t)0 - dm;  // |v| grows iff sign(v) == sign(step)
    return true;
}

// One N-word unit of a 32-bit linear ramp; x runs on (by reference) so the stores stay one in-order
// sw/add chain. Fully unrolled, GCC interleaves sw/add at ~1 IPC (~2 cycles/element); recomputing the
// base per unit lets GCC strength-reduce into out-of-address-order stores, which stall (measured,
// perf_experiments/make_loop_tight v3 vs v6).
template <uint32_t N, typename T>
FORCE_INLINE void fill_linear_unit(T* w, uint32_t& x, uint32_t d) {
#pragma GCC unroll 32
    for (uint32_t k = 0; k < N; ++k) {
        w[k] = (T)x;  // T = uint16_t keeps the low 16 bits (sh)
        x += d;
    }
}

// n elements (a whole number of N-element units) of the ramp x, x+d, ... (low sizeof(T) bytes of each)
template <uint32_t N, typename T>
FORCE_INLINE void fill_linear(T* w, uint32_t n, uint32_t x, uint32_t d) {
    T* const end = w + n;
#pragma GCC unroll 1
    for (; w != end; w += N) {
        fill_linear_unit<N>(w, x, d);
    }
}

// Raw cmd-buf issue of one 64-B TILE row write (see the TILE store below for the justification).
FORCE_INLINE void tile_row_issue(uint32_t buf, uint32_t src, uint32_t coord, uint32_t dst_lo) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_COORDINATE, coord);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_LO, dst_lo);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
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
    constexpr uint32_t staging_slot_base = get_compile_time_arg_val(8);  // 0: BRISC, staging_depth: NCRISC
    constexpr auto out_args = TensorAccessorArgs<9>();
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    static_assert(elem_bytes == sizeof(elem_t), "elements are 16- or 32-bit");
    static_assert(
        (value_encoding == ENCODE_BFLOAT16 || value_encoding == ENCODE_UINT16) == (elem_bytes == 2),
        "16-bit encodings use 2-byte elements");

    constexpr uint32_t faces_per_tile = 4;  // 32x32 tile = four 16x16 faces
    constexpr uint32_t unit_bytes = unit_elems * elem_bytes;
    constexpr uint32_t half_unit_bytes = unit_bytes / 2;  // one face row (16 elements)
    constexpr uint32_t slot_bytes = block_units * unit_bytes;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint64_t start = ((uint64_t)get_common_arg_val<uint32_t>(2) << 32) | get_common_arg_val<uint32_t>(1);
    const uint64_t step = ((uint64_t)get_common_arg_val<uint32_t>(4) << 32) | get_common_arg_val<uint32_t>(3);
    const uint32_t num_elems = get_common_arg_val<uint32_t>(5);
    const uint32_t page_elems =
        get_common_arg_val<uint32_t>(6);  // RM: elements per page (N interleaved, shard width sharded)

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t units_this_core = get_arg_val<uint32_t>(1);

    // Output page size: TILE = one tile; RM = one row page (the whole row interleaved, one shard width sharded).
    const uint32_t page_bytes = store_mapping == STORE_TILE ? face_bytes * faces_per_tile : page_elems * elem_bytes;
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    const uint32_t staging_base = get_write_ptr(cb_value_staging) + staging_slot_base * slot_bytes;
    const uint32_t num_blocks = (units_this_core + block_units - 1) / block_units;

    // int64 running value (wrapping uint64 arithmetic == two's-complement int64).
    uint64_t v = start + (uint64_t)first_unit * (uint64_t)unit_elems * step;

    static_assert(unit_elems == 32, "make loop unrolls one 32-element unit");
    const bool step_neg = (int64_t)step < 0;
    const uint64_t astep = step_neg ? (uint64_t)0 - step : step;
    const uint32_t tz_step = (uint32_t)__builtin_ctzll(astep);
    const uint64_t step_unit_last = (uint64_t)(unit_elems - 1) * step;
    const uint64_t step_unit = (uint64_t)unit_elems * step;

    static_assert(noc_mode == DM_DEDICATED_NOC, "raw TILE store assumes dedicated-NoC counters");
    constexpr uint32_t wbuf_a = write_cmd_buf;      // face-0 row
    constexpr uint32_t wbuf_b = write_reg_cmd_buf;  // face-1 row
    if constexpr (store_mapping == STORE_TILE) {
        if (units_this_core > 0) {
            // CTRL (acked unicast write), RET_ADDR_MID = 0, LEN = 64 B on buf A; mirror onto buf B.
            noc_async_write_one_packet_set_state(out.get_noc_addr(first_unit, 0), half_unit_bytes);
            const uint32_t ctrl = NOC_CMD_BUF_READ_REG(noc_index, wbuf_a, NOC_CTRL);
            const uint32_t self_coord = NOC_CMD_BUF_READ_REG(noc_index, wbuf_a, NOC_TARG_ADDR_COORDINATE);
            while (!noc_cmd_buf_ready(noc_index, wbuf_b));
            NOC_CMD_BUF_WRITE_REG(noc_index, wbuf_b, NOC_CTRL, ctrl);
            NOC_CMD_BUF_WRITE_REG(noc_index, wbuf_b, NOC_TARG_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, wbuf_b, NOC_TARG_ADDR_COORDINATE, self_coord);
            NOC_CMD_BUF_WRITE_REG(noc_index, wbuf_b, NOC_RET_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, wbuf_b, NOC_AT_LEN_BE, half_unit_bytes);
        }
    }

    uint32_t unit0 = first_unit;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                        ? (units_this_core - block * block_units)
                                        : block_units;
        const uint32_t slot_addr = staging_base + (block % staging_depth) * slot_bytes;

        const uint32_t block_elems = this_units * unit_elems;

        // ---- make_values_block ----
        if (block >= staging_depth) {
            DeviceZoneScopedN("slot_flush_wait");
            noc_async_writes_flushed();  // slot's previous writes have left L1
        }
        {
            DeviceZoneScopedN("make_values");
            elem_t* words = reinterpret_cast<elem_t*>(slot_addr);
            if constexpr (value_encoding == ENCODE_FLOAT32) {
                // Incremental encode (perf_experiments/f32_incremental_encode): the whole block, else
                // each unit, as one exact same-sign same-exponent run (add + store per element);
                // anything else takes the general int64 RNE encode per element.
                uint32_t b0, d;
                const uint64_t v_block_last = v + (uint64_t)(block_elems - 1) * step;
                if (linear_run<23>((int64_t)v, (int64_t)v_block_last, astep, tz_step, step_neg, b0, d)) {
                    fill_linear<unit_elems>(words, block_elems, b0, d);
                    v = v_block_last + step;
                } else {
                    for (uint32_t j = 0; j < this_units; ++j) {
                        elem_t* w = words + j * unit_elems;
                        if (linear_run<23>(
                                (int64_t)v, (int64_t)(v + step_unit_last), astep, tz_step, step_neg, b0, d)) {
                            fill_linear_unit<unit_elems>(w, b0, d);
                            v += step_unit;
                        } else {
                            for (uint32_t k = 0; k < unit_elems; ++k) {
                                w[k] = encode_float32((int64_t)v);
                                v += step;
                            }
                        }
                    }
                }
            } else if constexpr (value_encoding == ENCODE_BFLOAT16) {
                // Same shape as float32: the block (else each unit) as one exact bf16 run (add + sh per
                // element); else a unit exact in binary32 rounds each binary32 word to bf16; else the
                // general int64 -> binary32 RNE per element, then the bf16 RNE (double rounding = stock).
                uint32_t b0, d;
                const uint64_t v_block_last = v + (uint64_t)(block_elems - 1) * step;
                if (linear_run<7>((int64_t)v, (int64_t)v_block_last, astep, tz_step, step_neg, b0, d)) {
                    fill_linear<unit_elems>(words, block_elems, b0, d);
                    v = v_block_last + step;
                } else {
                    for (uint32_t j = 0; j < this_units; ++j) {
                        elem_t* w = words + j * unit_elems;
                        const int64_t va = (int64_t)v, vb = (int64_t)(v + step_unit_last);
                        if (linear_run<7>(va, vb, astep, tz_step, step_neg, b0, d)) {
                            fill_linear_unit<unit_elems>(w, b0, d);
                            v += step_unit;
                        } else if (linear_run<23>(va, vb, astep, tz_step, step_neg, b0, d)) {
#pragma GCC unroll 32
                            for (uint32_t k = 0; k < unit_elems; ++k) {
                                w[k] = (elem_t)rne_bf16(b0);
                                b0 += d;
                            }
                            v += step_unit;
                        } else {
                            for (uint32_t k = 0; k < unit_elems; ++k) {
                                w[k] = (elem_t)rne_bf16(encode_float32((int64_t)v));
                                v += step;
                            }
                        }
                    }
                }
            } else {
                // uint32 / int32 / uint16 = low bits of the int64 ramp: a wrapping 32-bit ramp, stored at
                // elem_t width, is bit-identical.
                fill_linear<unit_elems>(words, block_elems, (uint32_t)v, (uint32_t)step);
                v += (uint64_t)block_elems * step;  // keep the int64 ramp for the next block
            }
            asm volatile("" ::: "memory");  // plain L1 stores emitted before the NoC write reads the slot
        }

        // ---- store_block ----
        {
            DeviceZoneScopedN("store_issue");
            if constexpr (store_mapping == STORE_TILE) {
                for (uint32_t j = 0; j < this_units; ++j) {
                    const uint32_t src = slot_addr + j * unit_bytes;
                    const uint64_t dst = out.get_noc_addr(unit0 + j, 0);
                    const uint32_t coord = (uint32_t)(dst >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                    const uint32_t lo = (uint32_t)dst;
                    tile_row_issue(wbuf_a, src, coord, lo);
                    tile_row_issue(wbuf_b, src + half_unit_bytes, coord, lo + face_bytes);
                }
                noc_nonposted_writes_num_issued[noc_index] += 2 * this_units;
                noc_nonposted_writes_acked[noc_index] += 2 * this_units;
            } else {
                // One contiguous run per block, cut at page boundaries (one page when interleaved).
                uint32_t e = unit0 * unit_elems;
                const uint32_t elems_left = num_elems - e;
                uint32_t left = block_elems < elems_left ? block_elems : elems_left;
                uint32_t src = slot_addr;
                while (left > 0) {
                    const uint32_t page = e / page_elems;
                    const uint32_t off = e - page * page_elems;
                    const uint32_t room = page_elems - off;
                    const uint32_t len = left < room ? left : room;
                    noc_async_write(src, out.get_noc_addr(page, off * elem_bytes), len * elem_bytes);
                    src += len * elem_bytes;
                    e += len;
                    left -= len;
                }
            }
        }
        unit0 += this_units;
    }

    // ---- drain_writes ----
    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
}
