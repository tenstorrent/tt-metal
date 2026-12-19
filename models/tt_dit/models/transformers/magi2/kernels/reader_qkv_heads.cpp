// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// layer_kernels.qkv_heads_norm_rope: reader_qk_norm_rope.cpp reading q / k straight from the qkv matmul's output
// [1, 1, R, (H + 2 Hk) * 128] (q heads, k heads, v heads; what nlp_create_qkv_heads splits; QK_HK = Hk k / v heads,
// H by default) instead of the head split [1, H, R, 128] tensors. Unit u: u < UT q, else k; ur = head * RT + r
// (RT = R / 32 = RTM): qkv page r * 4 (H + 2 Hk) + (is_k ? 4 H : 0) + 4 head + c. The same tiles in the same order to
// the compute kernel (bit-identical). v: this reader also copies the v head tiles (DRAM -> L1 -> DRAM, no compute)
// into the per-segment v outputs [1, Hk, R_s, 128] (segment s = CFG sequence s: rows [0, R0T) and [R0T, RT) in row
// tiles), its share of the Hk * RT v units dealt like the q / k units (V_TOTAL over the same MHC_NCORES cores),
// interleaved with them. QKV_SPLIT: qkv in two row parts, pages from QKV_SPLIT on in the second (common arg 7;
// split_pages.hpp).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"
#include "split_pages.hpp"

#ifndef QKV_SPLIT
#define QKV_SPLIT 0
#endif

void kernel_main() {
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wq_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wk_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cos_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t sin_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t v0_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t v1_addr = get_common_arg_val<uint32_t>(6);
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_cs = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_nr = get_compile_time_arg_val(3);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(4);
    constexpr uint32_t cb_z = get_compile_time_arg_val(5);
    constexpr uint32_t UT = get_compile_time_arg_val(6);
    constexpr uint32_t RTM = get_compile_time_arg_val(7);  // row tiles (RT)
    constexpr uint32_t HALF_F = get_compile_time_arg_val(8);
    constexpr uint32_t cb_v = get_compile_time_arg_val(9);
    constexpr uint32_t R0T = get_compile_time_arg_val(10);  // row tiles of segment 0 (RTM: one segment)
    constexpr auto qkv_args = TensorAccessorArgs<11>();
    constexpr auto wq_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto v0_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto v1_args = TensorAccessorArgs<v0_args.next_compile_time_args_offset()>();
    constexpr uint32_t DT = 4, FP = 4096, BP = 2048, FACE = 1024;
    constexpr uint32_t HH = UT / RTM;  // local q heads
#ifndef QK_HK
#define QK_HK HH
#endif
    constexpr uint32_t HK = QK_HK;                     // local k / v heads
    constexpr uint32_t ROW_PAGES = (HH + 2 * HK) * DT;  // qkv pages per row tile
    constexpr uint32_t R1T = RTM - R0T;

    const uint32_t core_i = core_index();
    const auto [start, count] = core_work();
    constexpr uint32_t VBASE = V_TOTAL / MHC_NCORES, VREM = V_TOTAL % MHC_NCORES;
    const uint32_t vcount = VBASE + (core_i < VREM ? 1 : 0);
    const uint32_t vstart = core_i * VBASE + (core_i < VREM ? core_i : VREM);

    const auto s_qkv = TensorAccessor(qkv_args, qkv_addr);
    const auto s_qkv1 = TensorAccessor(qkv_args, QKV_SPLIT ? get_common_arg_val<uint32_t>(7) : qkv_addr);
    const auto s_wq = TensorAccessor(wq_args, wq_addr);
    const auto s_wk = TensorAccessor(wk_args, wk_addr);
    const auto s_cos = TensorAccessor(cos_args, cos_addr);
    const auto s_sin = TensorAccessor(sin_args, sin_addr);
    const auto s_v0 = TensorAccessor(v0_args, v0_addr);
    const auto s_v1 = TensorAccessor(v1_args, v1_addr);
    Noc noc;
    CircularBuffer cbx(cb_x), cbcs(cb_cs), cbw(cb_w), cbnr(cb_nr), cbrot(cb_rot), cbz(cb_z), cbv(cb_v);

    cbw.reserve_back(2 * DT);
    for (uint32_t c = 0; c < DT; ++c) {
        noc.async_read(s_wq, cbw, FP, {.page_id = c}, {.offset_bytes = c * FP});
        noc.async_read(s_wk, cbw, FP, {.page_id = c}, {.offset_bytes = (DT + c) * FP});
    }
    cbz.reserve_back(1);  // private zero face, never pushed
    const uint32_t zero_l1 = get_write_ptr(cb_z);
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
        for (uint32_t i = 0; i < FACE / 4; ++i) {
            z[i] = 0;
        }
    }
    noc.async_read_barrier();
    cbw.push_back(2 * DT);
    cbv.reserve_back(DT);  // private v staging (one unit), never pushed
    const uint32_t v_l1 = get_write_ptr(cb_v);

    // v unit j = head * RT + r: 4 tiles from qkv to v_s (s = segment of r)
    uint32_t v_done = 0;
    auto copy_v = [&](uint32_t target) {
        for (; v_done < target; ++v_done) {
            const uint32_t j = vstart + v_done;
            const uint32_t head = j / RTM, r = j - head * RTM;
            const uint32_t src = r * ROW_PAGES + (HH + HK) * DT + head * DT;
            for (uint32_t c = 0; c < DT; ++c) {
                uint32_t page = src + c;
                const auto& s = split_part<QKV_SPLIT>(s_qkv, s_qkv1, page);
                noc_async_read_page(page, s, v_l1 + c * BP);
            }
            noc_async_read_barrier();
            for (uint32_t c = 0; c < DT; ++c) {
                if (r < R0T) {
                    noc_async_write_page((head * R0T + r) * DT + c, s_v0, v_l1 + c * BP);
                } else {
                    noc_async_write_page((head * R1T + r - R0T) * DT + c, s_v1, v_l1 + c * BP);
                }
            }
            noc_async_writes_flushed();
        }
    };

    auto unit_of = [&](uint32_t idx) -> uint32_t {
        const uint32_t r = idx / (HH + HK), rem = idx - r * (HH + HK);
        return (rem >= HH ? UT : 0) + (rem >= HH ? rem - HH : rem) * RTM + r;
    };
    uint32_t prev_tr = 0xFFFFFFFFu, prev_cs = 0;
    auto read_inputs = [&](uint32_t u) {
        const bool is_k = u >= UT;
        const uint32_t ur = is_k ? u - UT : u;
        const uint32_t head = ur / RTM;
        const uint32_t tr = ur - head * RTM;
        const uint32_t src = tr * ROW_PAGES + (is_k ? HH * DT : 0) + head * DT;
        cbx.reserve_back(DT);
        for (uint32_t c = 0; c < DT; ++c) {
            uint32_t page = src + c;
            const auto& s = split_part<QKV_SPLIT>(s_qkv, s_qkv1, page);
            noc.async_read(s, cbx, BP, {.page_id = page}, {.offset_bytes = c * BP});
        }
        cbcs.reserve_back(2 * DT);
        if (tr == prev_tr) {
            noc_async_read(get_noc_addr(prev_cs), get_write_ptr(cb_cs), 2 * DT * FP);
        } else
        for (uint32_t c = 0; c < DT; ++c) {
            noc.async_read(s_cos, cbcs, FP, {.page_id = tr * DT + c}, {.offset_bytes = c * FP});
            noc.async_read(s_sin, cbcs, FP, {.page_id = tr * DT + c}, {.offset_bytes = (DT + c) * FP});
        }
        prev_tr = tr;
        prev_cs = get_write_ptr(cb_cs);
        noc.async_read_barrier();
        cbx.push_back(DT);
        cbcs.push_back(2 * DT);
    };
    if (count > 0) {
        read_inputs(unit_of(start));
    }
    for (uint32_t ui = start; ui < start + count; ++ui) {
        if (ui + 1 < start + count) {
            read_inputs(unit_of(ui + 1));
        }
        cbnr.wait_front(DT);
        cbrot.reserve_back(DT);
        const uint32_t src = get_read_ptr(cb_nr);
        const uint32_t dst = get_write_ptr(cb_rot);
        for (uint32_t f = 0; f < 2 * DT; ++f) {
            const uint32_t dc = f >> 1, dw = f & 1;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t d_addr = dst + dc * FP + (2 * h + dw) * FACE;
                uint32_t s_addr = zero_l1;
                if (f < 2 * HALF_F) {
                    const uint32_t s = f < HALF_F ? f + HALF_F : f - HALF_F;
                    s_addr = src + (s >> 1) * FP + (2 * h + (s & 1)) * FACE;
                }
                noc_async_read(get_noc_addr(s_addr), d_addr, FACE);
            }
        }
        noc_async_read_barrier();
        cbrot.push_back(DT);
        cbnr.pop_front(DT);
        // this core's v units in step with its q / k units (the copies run while the compute kernel works)
        copy_v(static_cast<uint32_t>((static_cast<uint64_t>(ui - start + 1) * vcount) / count));
    }
    copy_v(vcount);
    noc_async_write_barrier();
}
