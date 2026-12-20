// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

constexpr uint32_t Q = get_compile_time_arg_val(0);
constexpr uint32_t SLOTS = get_compile_time_arg_val(1);
constexpr uint32_t NL = get_compile_time_arg_val(2);
constexpr uint32_t PKT = get_compile_time_arg_val(3);
constexpr uint32_t META_P = get_compile_time_arg_val(4);
constexpr uint32_t REGION = get_compile_time_arg_val(5);
constexpr uint32_t RPP = PKT / STAGE_BYTES;
constexpr uint32_t NCHIPS = get_compile_time_arg_val(6);
constexpr auto ib_args = TensorAccessorArgs<7>();
constexpr auto o0_args = TensorAccessorArgs<ib_args.next_compile_time_args_offset()>();
constexpr auto o1_args = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
constexpr auto tail_args = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();
constexpr uint32_t TCOLS = SLOTS * 8;  // tiles across a tile row (6144 / 32)

void kernel_main() {
    size_t a = 0;
    const auto context = TensorAccessor(tail_args, get_arg_val<uint32_t>(a++), 64);
    const uint32_t inbox = get_arg_val<uint32_t>(a++);
    const uint32_t out0 = get_arg_val<uint32_t>(a++);
    const uint32_t out1 = get_arg_val<uint32_t>(a++);
    const uint32_t go_sem = get_arg_val<uint32_t>(a++);
    const uint32_t u0 = get_arg_val<uint32_t>(a++);  // my units [u0, u1) of (layer, tile row, slot)
    const uint32_t u1 = get_arg_val<uint32_t>(a++);
    const auto IB = TensorAccessor(ib_args, inbox, PKT);
    const auto O0 = TensorAccessor(o0_args, out0, 1088);
    const auto O1 = TensorAccessor(o1_args, out1, 1088);
    cb_reserve_back(1, 1);
    constexpr uint32_t stride = 32 * STAGE_BYTES + 8 * 1088 + 128;
    const uint32_t rows = ((get_write_ptr(1) + 63) & ~63u) + LANE * stride;  // 32 staged rows
    noc_async_read(context.get_noc_addr(0), rows, 64);
    noc_async_read_barrier();
    const uint32_t valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows)[3];
    const uint32_t tiles = rows + 32 * STAGE_BYTES;  // 8 tiles
    const uint32_t ptrs = tiles + 8 * 1088;          // the unit's 32 pointers
    const uint32_t go = get_semaphore(go_sem + LANE);
    const bool ok = wait_min(go, 1);
    // Keep both increments if the second arrives before the converter starts.
    if (!ok) {
        return;
    }
    constexpr uint32_t TR = Q / 32;
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t l = u / (TR * SLOTS);
        const uint32_t tr = u % TR;
        const uint32_t slot = (u / TR) % SLOTS;
        if (tr * 32 == PREFIX_TOKENS) {
            if (!wait_min(go, 2)) {
                return;
            }
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go), 0);
        }
        // Both processors consume both wakeups, then pack disjoint tile rows.
        {
            if ((tr & 1u) != LANE) {
                continue;
            }
        }
        const uint32_t t0 = tr * 32;  // the tile row's first token (local offset)
        const uint32_t live = valid <= t0 ? 0 : ((valid - t0) < 32 ? (valid - t0) : 32);
        uint32_t delta[32];
        if (live) {
            const uint32_t xy = get_arg_val<uint32_t>(a + slot);
            const uint32_t plan = get_write_ptr(0) + PLAN_OFFSET + (l * Q + tr * 32) * 4;
            noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFF, plan), ptrs, 128);
            noc_async_read_barrier();
        }
        volatile tt_l1_ptr uint32_t* pv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptrs);
        for (uint32_t i = 0; i < live; ++i) {
            const uint32_t pw = pv[i];
            const uint32_t src = pw >> 20, j = (pw >> 2) & 0x3FFFF;
            delta[i] = (pw & 3u) * 16;
            if (src >= NCHIPS || j >= (REGION - META_P) * RPP) {  // (never: a bad pointer reads nothing)
                continue;
            }
            noc_async_read(
                IB.get_noc_addr(src * REGION + META_P + j / RPP, (j % RPP) * STAGE_BYTES),
                rows + i * STAGE_BYTES,
                STAGE_BYTES);
        }
        noc_async_read_barrier();
        // Read a row once, placing both faces at the same time. All eight output
        // tiles are already resident here, so keep the row address in a register.
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t rb = rows + i * STAGE_BYTES + (i < live ? delta[i] : 0);
            const uint32_t er = (i / 16) * 32 + i % 16;
            const uint32_t dr = (i / 16) * 512 + (i % 16) * 16 + 64;
            if (i < live) {
                const auto exp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rb);
                const auto data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb + 16);
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t tb = tiles + k * 1088;
                    auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb + dr);
                    auto ex = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tb + er);
                    const uint32_t scales = exp[k];
                    const uint32_t v0 = data[k * 8 + 0];
                    const uint32_t v1 = data[k * 8 + 1];
                    const uint32_t v2 = data[k * 8 + 2];
                    const uint32_t v3 = data[k * 8 + 3];
                    const uint32_t v4 = data[k * 8 + 4];
                    const uint32_t v5 = data[k * 8 + 5];
                    const uint32_t v6 = data[k * 8 + 6];
                    const uint32_t v7 = data[k * 8 + 7];
                    // Schedule independent stores while the last L1 reads complete.
                    ex[0] = scales & 255;
                    ex[16] = scales >> 8;
                    dst[0] = v0;
                    dst[1] = v1;
                    dst[2] = v2;
                    dst[3] = v3;
                    dst[64] = v4;
                    dst[65] = v5;
                    dst[66] = v6;
                    dst[67] = v7;
                }
            } else {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t tb = tiles + k * 1088;
                    auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb + dr);
                    auto ex = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tb + er);
                    ex[0] = 0;
                    ex[16] = 0;
                    for (uint32_t j = 0; j < 4; ++j) {
                        dst[j] = 0;
                        dst[64 + j] = 0;
                    }
                }
            }
        }
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t tb = tiles + k * 1088;
            const uint32_t page = tr * TCOLS + slot * 8 + k;
            noc_async_write(tb, l ? O1.get_noc_addr(page) : O0.get_noc_addr(page), 1088);
        }
        // Once the source has drained it is safe to reuse the tile buffer.
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
