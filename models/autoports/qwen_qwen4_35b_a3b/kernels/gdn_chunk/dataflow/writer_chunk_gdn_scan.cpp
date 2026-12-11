// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// qwen4 copy of ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels (the phased scan),
// with the state update in fp32: S += ((dl - 1) I) @ S + kdec^T @ v_new packed with L1 accumulation in place
// (the stock (dl I) @ S cut S and dl to TF32 every chunk; tt/gdn_chunk.py, doc/PREFILL.md). The dl input is
// (dl - 1) I, made by tt/gdn_chunk.py from g.
//
// Phase B (scan) writer, value-parallel. This core produced ONE V-block (vb) of head h:
// columns [vb*Vt, vb*Vt+Vt) of the full V dimension. It writes that slice back into the full
// tensors o [BH, NC, C, V] and final_state [BH, K, V] using DRAM row stride Vt_full.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "chunk_gdn_fused_rt_args.hpp"

constexpr uint32_t cb_out = 16, cb_final = 27;

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);       // per-core V-block width (tiles)
    constexpr uint32_t Vt_full = get_compile_time_arg_val(3);  // full V (tiles) for row stride

    constexpr auto o_a = TensorAccessorArgs<4>();
    constexpr auto fs_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();

    const uint32_t h = get_arg_val<uint32_t>(fused_rt::kScanWriterHeadArg);  // the output row of this head
    const uint32_t vb = get_arg_val<uint32_t>(1);
    const uint32_t NC = get_arg_val<uint32_t>(2);
    const uint32_t o_addr = get_arg_val<uint32_t>(3);
    const uint32_t fs_addr = get_arg_val<uint32_t>(4);

    // Mixed precision: o is bf16 (cb_out), the final state is fp32 (cb_final). Each write MUST use
    // its own tile size, else the fp32 state written at the bf16 stride is garbage (and vice versa).
    const uint32_t tb_o = get_tile_size(cb_out);
    const uint32_t tb_fs = get_tile_size(cb_final);
    const auto o_acc = TensorAccessor(o_a, o_addr, tb_o);
    const auto fs_acc = TensorAccessor(fs_a, fs_addr, tb_fs);

    constexpr uint32_t cv = Ct * Vt;  // per-core [C, Vt] output slab
    constexpr uint32_t kv = Kt * Vt;  // per-core [K, Vt] final-state slab

    Noc noc;
    CircularBuffer cbout(cb_out);

#if defined(GDN_NCV)
    const uint32_t NCL = get_arg_val<uint32_t>(5);
#else
    const uint32_t NCL = NC;
#endif
    // o [BH, NC, C, V]: scatter this V-block back — row stride Vt_full, column offset vb*Vt.
    for (uint32_t c = 0; c < NCL; c++) {
        {
            DeviceZoneScopedN("ow_wait_cb");
            cbout.wait_front(cv);
        }
        DeviceZoneScopedN("ow_write");
        const uint32_t row_base = (h * NC + c) * Ct * Vt_full;
        auto src = use<CircularBuffer::AddrSelector::READ_PTR>(cbout);
        for (uint32_t r = 0; r < Ct; r++) {
            const uint32_t dst = row_base + r * Vt_full + vb * Vt;
            for (uint32_t vt = 0; vt < Vt; vt++) {
                noc.async_write(src, o_acc, tb_o, {.offset_bytes = (r * Vt + vt) * tb_o}, {.page_id = dst + vt});
            }
        }
        noc.async_write_barrier();
        cbout.pop_front(cv);
    }

#if defined(GDN_NCV)
    // the chunks past the valid rows: zeros (finite, deterministic) from the hardware zero region
    for (uint32_t c = NCL; c < NC; c++) {
        const uint32_t row_base = (h * NC + c) * Ct * Vt_full;
        for (uint32_t r = 0; r < Ct; r++) {
            for (uint32_t vt = 0; vt < Vt; vt++) {
                const uint64_t d = o_acc.get_noc_addr(row_base + r * Vt_full + vb * Vt + vt);
                for (uint32_t off = 0; off < tb_o; off += MEM_ZEROS_SIZE) {
                    noc_async_write(MEM_ZEROS_BASE, d + off, MEM_ZEROS_SIZE);
                }
            }
        }
    }
    noc_async_write_barrier();
#endif
    // final_state [BH, K, V]: same V-block slicing (row stride Vt_full over K rows).
    // the compute updates the state in place in cb_S (8) and pushes one tile into cb_final when it is final: the
    // state is read from cb_S's base (this RISC never moved cb_S's read pointer)
    CircularBuffer cbfs(cb_final);
    cbfs.wait_front(1);
    CircularBuffer cbS(8);
    const uint32_t row_base = h * Kt * Vt_full;
    auto src = use<CircularBuffer::AddrSelector::READ_PTR>(cbS);
    for (uint32_t r = 0; r < Kt; r++) {
        const uint32_t dst = row_base + r * Vt_full + vb * Vt;
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc.async_write(src, fs_acc, tb_fs, {.offset_bytes = (r * Vt + vt) * tb_fs}, {.page_id = dst + vt});
        }
    }
    noc.async_write_barrier();
    cbfs.pop_front(1);
}
