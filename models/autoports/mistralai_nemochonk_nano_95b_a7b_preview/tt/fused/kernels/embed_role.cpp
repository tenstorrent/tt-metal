// SPDX-License-Identifier: Apache-2.0
// EMBED role (embed.py): X[b, s, :] = tok_embeddings[tok[b]] for the 3 streams, on the hub cores in the hub layout.
//
// Hub core h owns the D columns [d0, d0 + nd) of every user (nd = D / H). NCRISC reads the token ids (one DRAM
// page of uint32), then per user b < B the 16-element runs of its embedding row (bf16, 32 B each) straight into
// their places in a bf16 staging CB laid out like the hub's flat tiles ([RT][F] tiles of 1024 elements; inside a
// row tile, [R,32] tiles: face0 R x 16, face1 R x 16). TRISC converts the staging tiles to fp32 and packs each
// three times, into the three streams of the persistent X (a tensor-backed CB, [3][RT][F] tiles).
// Rows >= B of the last row tile are zero.
#include "fused_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#endif

namespace {
constexpr uint32_t cb_e = get_named_compile_time_arg_val("emb_cb_e");
constexpr uint32_t cb_x = get_named_compile_time_arg_val("emb_cb_x");
constexpr uint32_t cb_tok = get_named_compile_time_arg_val("emb_cb_tok");
constexpr uint32_t cb_row = get_named_compile_time_arg_val("emb_cb_row");
constexpr uint32_t R = get_named_compile_time_arg_val("emb_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("emb_RT");
constexpr uint32_t F = get_named_compile_time_arg_val("emb_F");
constexpr uint32_t NT = RT * F;  // staging tiles
}  // namespace

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    // per-core args: tok DRAM addr, tok page bytes, emb DRAM addr, emb page bytes (one row), B, d0, nd, h_off
    ncf::ArgCursor a{0, false};
    const uint32_t tok_addr = a.next();
    const uint32_t tok_bytes = a.next();
    const uint32_t emb_addr = a.next();
    const uint32_t emb_row = a.next();
    const uint32_t B = a.next();
    const uint32_t d0 = a.next();
    const uint32_t nd = a.next();
    const uint32_t h_off = a.next();  // this hub core's first element in a row tile (h * F * 1024)
    const uint32_t scratch = get_write_ptr(cb_tok);  // the token ids
    cb_reserve_back(cb_e, NT);
    const uint32_t base = get_write_ptr(cb_e);
    if (B < RT * R) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
        for (uint32_t i = 0; i < NT * 512; ++i) {
            z[i] = 0;
        }
    }
    const InterleavedAddrGen<true> tok_gen = {.bank_base_address = tok_addr, .page_size = tok_bytes};
    noc_async_read(get_noc_addr(0, tok_gen), scratch, tok_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* toks = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch);
    const InterleavedAddrGen<true> emb_gen = {.bank_base_address = emb_addr, .page_size = emb_row};
    tr.mark(0x701);
    // DRAM reads keep the source's 64 B alignment, so read each user's contiguous slice into a staging row, then
    // scatter its 32 B runs locally (L1 to L1 needs 16 B alignment only)
    const uint32_t stage = get_write_ptr(cb_row);
    const uint64_t me = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    for (uint32_t b = 0; b < B; ++b) {
        int32_t t = toks[b];
        if (t < 0) {
            t = 0;  // inactive row: any valid row (its results are never used)
        }
        const uint32_t rt = b / R, r = b % R;
        noc_async_read(get_noc_addr((uint32_t)t, emb_gen) + d0 * 2, stage, nd * 2);
        noc_async_read_barrier();
        for (uint32_t k = 0; k < nd; k += 16) {
            const uint32_t d = d0 + k;
            const uint32_t off = (d >> 5) * 32 * R + ((d >> 4) & 1) * 16 * R + r * 16 - h_off + rt * F * 1024;
            noc_async_write(stage + k * 2, me | (base + off * 2), 32);
        }
        noc_async_write_barrier();
    }
    noc_async_read_barrier();
    tr.mark(0x702);
    cb_push_back(cb_e, NT);
#elif defined(COMPILE_FOR_BRISC)
#else
    compute_kernel_hw_startup(cb_e, cb_x);
    cb_wait_front(cb_e, NT);
    cb_reserve_back(cb_x, 3 * NT);  // X is persistent (tensor-backed): packed in place, out of order
    copy_init(cb_e);
    pack_reconfig_data_format(cb_x);
    for (uint32_t i = 0; i < NT; ++i) {
        tile_regs_acquire();
        copy_tile(cb_e, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < 3; ++s) {
            pack_tile<true>(0, cb_x, s * NT + i);
        }
        tile_regs_release();
    }
    cb_push_back(cb_x, 3 * NT);
    cb_pop_front(cb_e, NT);
    tr.mark(0x703);
#endif
}
