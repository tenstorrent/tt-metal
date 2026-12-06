// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), worker c (hidden column c of all four branches), data-movement kernel on NOC 0 (the writer
// slot): everything but the weights (the NOC 1 kernel streams those, so the latency-critical exchanges never share
// links with them).  Order: residual tiles (b, c) and the four 64 B gamma pages (transaction id 3); gamma pages -> row
// 0 of a tile each (the row the compute kernel's ROW broadcast reads); push x / gamma; wait for the 4 r tiles (stats
// reducers' multicast); once the compute kernel has the 9 partial tiles, send tile n to slot c of reducer n's landing
// CB and raise that reducer's semaphore; wait for the 8 lr tiles (reducers' multicast), push them; write the block
// tile. gamma is a ROW_MAJOR [256, 32] bf16 tensor ((1 + w) / 4 flat, one page per 32 values). Named compile-time args:
// cb_x, cb_gs, cb_g, cb_r, cb_lr, cb_zero, cb_q, cb_part, cb_out, sem_part, hidden_tiles, branches, lr_tiles, npart.
// Compile-time args: TensorAccessorArgs for residual, gamma, block. Runtime args: 0 residual addr, 1 gamma addr, 2
// block addr, 3 c, 4.. npart (noc x, noc y) of the reducer cores.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "hr_common.h"
#ifdef HR_PACK_USERS
#include "../../ar_pack/kernels/ar_pack.h"
#endif
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(1);
    const uint32_t block_addr = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_gs = get_named_compile_time_arg_val("cb_gs");
    constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t lr_tiles = get_named_compile_time_arg_val("lr_tiles");
    constexpr uint32_t npart = get_named_compile_time_arg_val("npart");
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto block_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();

    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const auto block = TensorAccessor(block_args, block_addr);
#ifdef HR_ABSORB
    // absorbed write: runtime args 4 + 2 * npart + (0, 1, 2) = addresses of the all-reduced block output, the previous
    // coefficient vector and the new residual; this worker computes R'[b][c] = R[b][c] + bf16(reduced[c] * coef_b) for
    // its column and writes it
    constexpr auto reduced_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();
    constexpr auto cprev_args = TensorAccessorArgs<reduced_args.next_compile_time_args_offset()>();
    constexpr auto rnew_args = TensorAccessorArgs<cprev_args.next_compile_time_args_offset()>();
    const auto reduced = TensorAccessor(reduced_args, get_arg_val<uint32_t>(4 + 2 * npart));
    const auto cprev = TensorAccessor(cprev_args, get_arg_val<uint32_t>(5 + 2 * npart));
    const auto rnew = TensorAccessor(rnew_args, get_arg_val<uint32_t>(6 + 2 * npart));
#endif
    const Noc noc;
    DataflowBuffer x(cb_x);
    DataflowBuffer gs(cb_gs);
    DataflowBuffer g(cb_g);
    DataflowBuffer r(cb_r);
    DataflowBuffer lr(cb_lr);
    DataflowBuffer q(cb_q);
    DataflowBuffer part(cb_part);
    DataflowBuffer out(cb_out);
    const uint32_t x_bytes = get_tile_size(cb_x);
    const uint32_t q_bytes = get_tile_size(cb_q);
    constexpr uint32_t gamma_bytes = 64;
    constexpr uint32_t r_bytes = get_named_compile_time_arg_val("r_page");  // pages carry a flag tail (hr_common.h)
    constexpr uint32_t lr_bytes = get_named_compile_time_arg_val("lr_page");
    constexpr uint32_t part_bytes = get_named_compile_time_arg_val("part_page");

#ifdef HR_ABSORB
    DataflowBuffer xr(get_named_compile_time_arg_val("cb_xr"));
    DataflowBuffer red(get_named_compile_time_arg_val("cb_red"));
    DataflowBuffer coef(get_named_compile_time_arg_val("cb_coef"));
    DataflowBuffer cv(get_named_compile_time_arg_val("cb_cv"));
    DataflowBuffer rw(get_named_compile_time_arg_val("cb_rw"));
    xr.reserve_back(branches);
    red.reserve_back(1);
    coef.reserve_back(branches);
    cv.reserve_back(1);
#else
    x.reserve_back(branches);
#endif
    gs.reserve_back(branches);
    g.reserve_back(branches);
    r.reserve_back(branches);
    lr.reserve_back(lr_tiles);
    hr_clear_flags(r.get_write_ptr(), r_bytes, branches);
    hr_clear_flags(lr.get_write_ptr(), lr_bytes, lr_tiles);
    {  // the flag tails of the partial pages (the compute kernel packs only the tile part): set once, sent with the
       // tile
        const uint32_t q_base = q.get_read_ptr();
        for (uint32_t n = 0; n < npart; ++n) {
            *hr_flag_word(q_base + n * part_bytes, part_bytes) = 1;
        }
    }
    NocOptVals trid3;
    trid3.trid = 3;
    {
        DeviceZoneScopedN("wr_x");
        for (uint32_t b = 0; b < branches; ++b) {
#ifdef HR_ABSORB
            noc.async_read<NocOptions::TXN_ID>(
                residual, xr, x_bytes, {.page_id = hidden_tiles * b + c}, {.offset_bytes = b * x_bytes}, trid3);
#else
            noc.async_read<NocOptions::TXN_ID>(
                residual, x, x_bytes, {.page_id = hidden_tiles * b + c}, {.offset_bytes = b * x_bytes}, trid3);
#endif
            noc.async_read<NocOptions::TXN_ID>(
                gamma, gs, gamma_bytes, {.page_id = hidden_tiles * b + c}, {.offset_bytes = b * gamma_bytes}, trid3);
        }
#ifdef HR_ABSORB
#ifdef HR_PACK_USERS
        // packed all-reduce payload (ar_pack): the column's B live rows are 2 runs of B * 32 B, the dead rows are
        // zeroed (the zeroing is a NoC loopback read: the transaction-id barrier below does not cover it, the read
        // barrier does)
        ar_pack::gather_tile<HR_PACK_USERS>(noc, reduced, red, 0, c);
#else
        noc.async_read<NocOptions::TXN_ID>(reduced, red, x_bytes, {.page_id = c}, {.offset_bytes = 0}, trid3);
#endif
        noc.async_read<NocOptions::TXN_ID>(cprev, cv, 256, {.page_id = 0}, {.offset_bytes = 0}, trid3);
#endif
        dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
        noc.async_read_barrier<NocOptions::TXN_ID>(trid3);
#ifdef HR_PACK_USERS
        noc.async_read_barrier();  // the untagged gather reads and the dead-row zeroing
#endif
        // gamma page b -> row 0 of tile b: columns 0..15 are words 0..15 of face 0, columns 16..31 words 256..271 of
        // face 1
        const CoreLocalMem<volatile uint16_t> src(gs.get_write_ptr());
        const CoreLocalMem<volatile uint16_t> dst(g.get_write_ptr());
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t i = 0; i < 16; ++i) {
                dst[b * 1024 + i] = src[b * 32 + i];
                dst[b * 1024 + 256 + i] = src[b * 32 + 16 + i];
            }
        }
#ifdef HR_ABSORB
        {  // coefficient tile of branch b: column 0 = coef[b * 32 + row]
            const CoreLocalMem<volatile uint16_t> vec(cv.get_write_ptr());
            const CoreLocalMem<volatile uint16_t> tiles(coef.get_write_ptr());
            for (uint32_t b = 0; b < branches; ++b) {
                for (uint32_t r = 0; r < 32; ++r) {
                    tiles[b * 1024 + (r >> 4) * 512 + (r & 15) * 16] = vec[b * 32 + r];
                }
            }
        }
        xr.push_back(branches);
        red.push_back(1);
        coef.push_back(branches);
#else
        x.push_back(branches);
#endif
        g.push_back(branches);
    }
#if defined(HR_ABSORB) && defined(HR_FAULT_RNEW_EARLY)
    {  // FAULT INJECTION (tests/perf/hcdense/sim_inplace_fault.py only): the R' write BEFORE the r flags
        rw.wait_front(branches);
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_write(rw, rnew, x_bytes, {.offset_bytes = b * x_bytes}, {.page_id = hidden_tiles * b + c});
        }
    }
#endif
    {
        DeviceZoneScopedN("wr_r");
        hr_wait_flags(r.get_write_ptr(), r_bytes, branches);
        r.push_back(branches);
    }
#if defined(HR_ABSORB) && !defined(HR_FAULT_RNEW_EARLY)
    {  // R' tiles (packed by the compute kernel next to the norm input) -> the new residual; the write barriers below
       // cover them. After the r flags on purpose: r exists only once every stats core has read its residual tiles, so
       // R' may overwrite R in place (rnew == residual, QWEN4_HC_R_L1: one L1 buffer instead of two); this core's own
       // tiles (b, c) were read above and no other core reads them
        DeviceZoneScopedN("wr_rnew");
        rw.wait_front(branches);
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_write(rw, rnew, x_bytes, {.offset_bytes = b * x_bytes}, {.page_id = hidden_tiles * b + c});
        }
    }
#endif
    // the partial tiles go out in two phases: the 8 rank tiles as soon as the down matmul of the 4 rank chunks is done,
    // the inject tile (its 4 weight tiles come last) after; tile + flag tail travel as one packet stream (hr_common.h)
    const uint32_t land = part.get_write_ptr() + c * part_bytes;
    for (uint32_t phase = 0; phase < 2; ++phase) {
        const uint32_t n0 = phase == 0 ? 0 : npart - 1;
        const uint32_t n1 = phase == 0 ? npart - 1 : npart;
        {
            DeviceZoneScopedN("wr_waitq");
            q.wait_front(n1 - n0);
        }
        DeviceZoneScopedN("wr_part");
        const uint32_t src = q.get_read_ptr();
        for (uint32_t n = n0; n < n1; ++n) {
            hr_send(
                noc,
                src + (n - n0) * part_bytes,
                part_bytes,
                get_arg_val<uint32_t>(4 + 2 * n),
                get_arg_val<uint32_t>(5 + 2 * n),
                land);
        }
        noc.async_write_barrier();
        q.pop_front(n1 - n0);
    }
    {
        DeviceZoneScopedN("wr_lr");
        hr_wait_flags(lr.get_write_ptr(), lr_bytes, lr_tiles);
        lr.push_back(lr_tiles);
    }
    {
        DeviceZoneScopedN("wr_out");
        out.wait_front(1);
        noc.async_write(out, block, get_tile_size(cb_out), {.offset_bytes = 0}, {.page_id = c});
        noc.async_write_barrier();
        out.pop_front(1);
#ifdef HR_ABSORB
        rw.pop_front(branches);
#endif
    }
}
