// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_OWNER_CMP_EXACT / DSV41_FUSE_KEY_CHAIN_EXACT (tt/fused_norm16.py). The ttsim bench kernel of variant
// ok_x of cases owner_cmp and key_chain, clang-formatted (the case copy is the same text).
//
// Exact rms_norm core of the ok_x variants (owner_cmp: W = 512, key_chain: W = 128), reader (RISC-V 1). The norm core
// runs the stock rms_norm maths in a 16-bit DST (nrm16_compute.cpp); this kernel fills its CBs the way the stock reader
// does (layernorm/device/kernels/dataflow/reader_unary_interleaved_ln.cpp):
//   N_SC   reduce scaler, bf16: zero tile, row 0 of every face = 1.0 (reduce_helpers_dataflow.inl fill_each_face_row0)
//   N_EPS  eps, bf16: the fp32 eps truncated to its top 16 bits (>> 16) in column 0 of faces 0 and 2
//          (generate_bcast_col_scalar; the stock leaves the other columns unset, here they are 0: only column 0
//          is read)
//   N_G    gamma tiles 0..WT-1 from DRAM (row 0 = gamma, the row broadcast reads row 0)
//   N_X    the WT x tiles (bf16): source core j writes its tile into slot j of N_X on this core (N_X spans every core
//          of the program, so its L1 address is the same everywhere) and then increments SEM_X here; pushed once
//          SEM_X == WT.
// Compile-time args: 0 WT, 1 fp32 bits of eps, 2+ TensorAccessorArgs of gamma.   Runtime args: 0 gamma address.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t N_X = 20, N_SC = 21, N_EPS = 22, N_G = 23;
constexpr uint32_t SEM_X = 1;
constexpr uint32_t T2 = 2048;

FORCE_INLINE void zero_tile(uint32_t addr) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < T2; o += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + o, T2 - o < MEM_ZEROS_SIZE ? T2 - o : MEM_ZEROS_SIZE);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr auto g_args = TensorAccessorArgs<2>();
    const auto ga = TensorAccessor(g_args, get_arg_val<uint32_t>(0), T2);

    cb_reserve_back(N_X, WT);  // written remotely, slot j by source core j
    cb_reserve_back(N_SC, 1);
    cb_reserve_back(N_EPS, 1);
    cb_reserve_back(N_G, WT);
    const uint32_t sc = get_write_ptr(N_SC), ep = get_write_ptr(N_EPS), gb = get_write_ptr(N_G);
    zero_tile(sc);
    zero_tile(ep);
    for (uint32_t t = 0; t < WT; ++t) {
        noc_async_read(ga.get_noc_addr(t), gb + t * T2, T2);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sc);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t c = 0; c < 16; ++c) {
            s[f * 256 + c] = 0x3F80;  // bf16 1.0
        }
    }
    volatile tt_l1_ptr uint16_t* e = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ep);
    const uint16_t ev = static_cast<uint16_t>(EPS_BITS >> 16);
    for (uint32_t k = 0; k < 4; k += 2) {
        for (uint32_t r = 0; r < 256; r += 16) {
            e[(k << 8) + r] = ev;
        }
    }
    cb_push_back(N_SC, 1);
    cb_push_back(N_EPS, 1);
    cb_push_back(N_G, WT);

    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X)), WT);
    cb_push_back(N_X, WT);
}
