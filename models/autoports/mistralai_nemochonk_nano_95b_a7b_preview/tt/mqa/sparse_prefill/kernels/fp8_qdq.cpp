// SPDX-License-Identifier: Apache-2.0
// fp8idx.qdq_rows in one program (NEMOCHONK_MQA_FP8QDQ_FUSED): per row of 128 values, the reference act_quant
// fp8_qdq_groups(x, 128, floor=1e-10) by the decode stage's integer code (../../kernels/mqa_fp8.h, host-tested
// bit-exact vs torch), BRISC and NCRISC (alternate tile rows). In: TILE [1, H, T, 128] fp32 (ES = 4) or bf16 (ES = 2);
// out: TILE [1, H, T, 128] bf16 (the qdq'd values have 4 significant bits: exact in bf16).
// A work item is one tile row (32 rows x 4 tiles); per-core RT args: first item, count.
#include "../../../fused/kernels/fused_common.hpp"
#include "../../kernels/mqa_fp8.h"

#define NAMED(x) get_named_compile_time_arg_val(x)
constexpr uint32_t ES = NAMED("ES");
constexpr uint32_t cb_bs = NAMED("cb_bs");
constexpr uint32_t IN_TILE = 1024 * ES;
constexpr uint32_t HALF = 4 * IN_TILE + 4 * 2048;  // scratch per RISC: 4 input tiles, 4 output tiles

// element (r, c) of a 32x32 tile: face (r / 16, c / 16), row-major inside the face
FORCE_INLINE uint32_t tidx(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t me = 0;
#else
    constexpr uint32_t me = 1;
#endif
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> ig{.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = IN_TILE};
    const InterleavedAddrGen<true> og{.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = 2048};
    const uint32_t bs = get_write_ptr(cb_bs) + me * HALF;
    const uint32_t ob = bs + 4 * IN_TILE;
    volatile tt_l1_ptr uint32_t* in32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs);
    volatile tt_l1_ptr uint16_t* in16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bs);
    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob);
    for (uint32_t j = me; j < n; j += 2) {
        const uint32_t item = i0 + j;  // tile row: tiles 4 item .. 4 item + 3
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_read(ig.get_noc_addr(4 * item + t), bs + t * IN_TILE, IN_TILE);
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t amax = 0;
            for (uint32_t c = 0; c < 128; ++c) {
                const uint32_t k = (c >> 5) * 1024 + tidx(r, c & 31);
                const uint32_t u = ES == 4 ? in32[k] : ((uint32_t)in16[k] << 16);
                const uint32_t a = u & 0x7FFFFFFFu;
                amax = a > amax ? a : amax;
            }
            const int32_t se = mqa_fp8::scale_exp(amax);
            for (uint32_t c = 0; c < 128; ++c) {
                const uint32_t k = (c >> 5) * 1024 + tidx(r, c & 31);
                const uint32_t u = ES == 4 ? in32[k] : ((uint32_t)in16[k] << 16);
                out[k] = (uint16_t)(mqa_fp8::qdq(u, se) >> 16);
            }
        }
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_write(ob + t * 2048, og.get_noc_addr(4 * item + t), 2048);
        }
        noc_async_write_barrier();
    }
#endif
}
