// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer: o per token into the caller's [B, T, HV, V] tensor in the input dtype; the state [K, V] per token (verify
// slots) or once (final), into the caller's layouts. Device 2.0 API.
//
// The core runs one unit: V-slice s of head (b, hv), the V tile columns [s*Vs, s*Vs + Vs) of the head's Vt
// (../fused_recurrent_gdn_units.hpp).
//
// o arrives as Vs fp32 tiles of 16x32 (row 0 = o; see ../fused_recurrent_gdn_cb.hpp): the core writes the two face
// rows (16 elements each) of tile j into row hv % 32 of tile ((b*T + t) * ceil(HV/32) + hv/32) * Vt + s*Vs + j of the
// output, 64 B
// of fp32 or, for a bf16 output, 32 B of bf16 that the RISC rounds (to nearest even) into the obf16 scratch first.
// DRAM writes are 16-byte aligned, so the rows go straight to their place; no other core writes that row.
//
// The state tiles are written as they arrive: the compute packs state_out in (i, j) order, so the writer waits for
// them cumulatively in groups of Vs (one i row of the slice) and issues each group's NoC writes at once, instead of
// waiting for all Kt*Vs tiles and then writing them after the last token. Tile (i, j) of the slice goes to the head's
// tile (i, s*Vs + j). The CB memory is read by the NoC asynchronously, so a group
// is popped only after the token's single write barrier; state_out holds two states of the unit, so the compute can
// pack the next token meanwhile.
//
// Per-token state goes to [B, T, HV, K, V]: slab (b*T + t) * HV + hv, the caller's layout, no host relayout. In ring
// mode (the Qwen3.6 verify path) it goes token-major into the ring: slab t*BH + h, so the [T*BH, K, V] ring reads as
// [T, B, HV, K, V] and the host commits by choosing the next call's block index. The final state goes to slab h of
// [B, HV, K, V], which is also rows [0:B] of the caller's state when the output aliases it (inplace_final_state).
//
// Every runtime argument is common to the cores; the core index is the core's coordinates, c = x * grid_y + y, and
// the unit map gives its unit.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include "../fused_recurrent_gdn_cb.hpp"
#include "../fused_recurrent_gdn_units.hpp"

namespace cb = gdn_decode_cb;

namespace {
// Byte offset of face column f of row r in a 32x32 tile of e-byte elements (faces 0..3 are rows 0-15 / 16-31 by
// columns 0-15 / 16-31; a face is 16 x 16 elements).
constexpr uint32_t tile_row_off(uint32_t r, uint32_t f, uint32_t e) {
    return ((r / 16u) * 2u + f) * 256u * e + (r % 16u) * 16u * e;
}
// fp32 bits -> bf16 bits, round to nearest even (a NaN keeps its quiet bit).
inline uint32_t to_bf16(uint32_t w) {
    if ((w & 0x7F800000u) == 0x7F800000u && (w & 0x007FFFFFu) != 0u) {
        return (w >> 16) | 0x40u;
    }
    return (w + 0x7FFFu + ((w >> 16) & 1u)) >> 16;
}
// The compiler must not move the RISC's L1 accesses across a NoC write issue (MMIO).
inline void compiler_fence() { asm volatile("" ::: "memory"); }
}  // namespace

void kernel_main() {
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);
    constexpr uint32_t per_token = get_arg(args::per_token);
    constexpr uint32_t ring = get_arg(args::ring);      // per-token state token-major into the ring
    constexpr uint32_t o_bf16 = get_arg(args::o_bf16);  // o's dtype (the input dtype)
    constexpr uint32_t HV = get_arg(args::HV);
    constexpr uint32_t NV = get_arg(args::NV);  // V-slices per head
    constexpr uint32_t Vs = Vt / NV;            // the unit's V tile columns

    const uint32_t T = get_arg(args::T);
    const uint32_t BH = get_arg(args::BH);  // the ring's token-major stride
    const uint32_t grid_y = get_arg(args::grid_y);
    const uint32_t core = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const auto units = gdn_decode_units::core_units(get_arg(args::N), get_arg(args::C), core);
    const auto unit = gdn_decode_units::unit_at(units.first, HV, NV);  // one unit per core in this build
    const uint32_t h = unit.b * HV + unit.hv;
    const uint32_t v_col0 = unit.s * Vs;  // the slice's first V tile column

    // o: 32x32 tiles of the output dtype in DRAM, fp32 16x32 tiles in the buffer; the state: 32x32 fp32 tiles.
    constexpr uint32_t e_o = o_bf16 ? 2u : 4u;
    constexpr uint32_t o_row_tb = 16u * e_o;               // one face row of the output: the 16 live elements of a face
    constexpr uint32_t cb_face_tb = cb::face_bytes_16x16;  // the fp32 buffer tile's faces
    constexpr uint32_t st_tb = cb::tile_bytes(cb::tile_32x32);
    constexpr uint32_t o_cb_tb = cb::tile_bytes(cb::tile_16x32);  // the out16 entry
    const auto o_acc = TensorAccessor(tensor::o);
    const auto st_acc = TensorAccessor(tensor::state);

    constexpr uint32_t kv = Kt * Vt;   // the head's state tiles: the page arithmetic
    constexpr uint32_t kvs = Kt * Vs;  // the unit's state tiles: the buffer
    constexpr uint32_t group = Vs;     // state tiles per wait: one i row of the compute's (i, j) pack order
    constexpr uint32_t HV_t = (HV + 31u) / 32u;
    const uint32_t b = unit.b;
    const uint32_t hv = unit.hv;
    const uint32_t vr = hv % 32u, vpr = hv / 32u;  // o's row within the tile, tile row

    Noc noc;
    // As a NoC write source a dataflow buffer is its read pointer.
    DataflowBuffer cbout(dfb::out16);
    DataflowBuffer cbst(dfb::state_out);
    // obf16: the bf16 rows of one token's o, writer-private, bound only for a bf16 output.
    uint32_t obf_base = 0;
    if constexpr (o_bf16) {
        const Scratchpad<uint32_t> obf16(*scratch::get_token_if_present<"obf16">());
        obf_base = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(obf16.local_mem()));
    }
    const CoreLocalMem<uint32_t> obf_src(obf_base);

    // Token t's o tiles: wait for all Vs (the vector pass pushes them together), write row 0 of each (its two face
    // rows) into row vr of the slice's output tiles of (b, t). For a bf16 output the rows are rounded into the scratch
    // first; the scratch is reused only after the token's write barrier.
    auto issue_o = [&](uint32_t t) {
        cbout.wait_front(Vs);
        const uint32_t page0 = ((b * T + t) * HV_t + vpr) * Vt + v_col0;
        if constexpr (o_bf16) {
            // Released (written back on Quasar DM) before the NoC reads the rows.
            const auto obf_lock = obf_src.scoped_lock(Vs * 2u * o_row_tb / sizeof(uint32_t));
            const tt_l1_ptr uint32_t* __restrict__ src =
                reinterpret_cast<const tt_l1_ptr uint32_t*>(cbout.get_read_ptr());
            tt_l1_ptr uint32_t* __restrict__ dst = reinterpret_cast<tt_l1_ptr uint32_t*>(obf_base);
            for (uint32_t j = 0; j < Vs; j++) {
                for (uint32_t f = 0; f < 2; f++) {
                    const tt_l1_ptr uint32_t* row = src + (j * o_cb_tb + f * cb_face_tb) / 4;
                    tt_l1_ptr uint32_t* out = dst + (j * 2 + f) * 8;
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; w++) {
                        out[w] = to_bf16(row[2 * w]) | (to_bf16(row[2 * w + 1]) << 16);
                    }
                }
            }
            compiler_fence();
        }
        for (uint32_t j = 0; j < Vs; j++) {
            for (uint32_t f = 0; f < 2; f++) {
                if constexpr (o_bf16) {
                    noc.async_write(
                        obf_src,
                        o_acc,
                        o_row_tb,
                        {.offset_bytes = (j * 2 + f) * 32u},
                        {.page_id = page0 + j, .offset_bytes = tile_row_off(vr, f, e_o)});
                } else {
                    noc.async_write(
                        cbout,
                        o_acc,
                        o_row_tb,
                        {.offset_bytes = j * o_cb_tb + f * cb_face_tb},
                        {.page_id = page0 + j, .offset_bytes = tile_row_off(vr, f, e_o)});
                }
            }
        }
    };
    // One state of the unit: its kvs tiles into the slice's pages of the head at base_page, issued group by group as
    // they become visible (cumulative waits; the read pointer does not move until the pop after the barrier). Group i
    // is row i of the slice: tiles (i, 0 .. Vs - 1).
    auto issue_state = [&](uint32_t base_page) {
        for (uint32_t i = 0; i < Kt; i++) {
            cbst.wait_front((i + 1) * group);
            for (uint32_t j = 0; j < Vs; j++) {
                noc.async_write(
                    cbst,
                    st_acc,
                    st_tb,
                    {.offset_bytes = (i * Vs + j) * st_tb},
                    {.page_id = base_page + i * Vt + v_col0 + j});
            }
        }
    };

    for (uint32_t t = 0; t < T; t++) {
        issue_o(t);
        if constexpr (per_token) {
            const uint32_t slab = ring ? (t * BH + h) : ((b * T + t) * HV + hv);
            issue_state(slab * kv);
        }
        noc.async_write_barrier();
        cbout.pop_front(Vs);
        if constexpr (per_token) {
            cbst.pop_front(kvs);
        }
    }
    if constexpr (!per_token) {
        issue_state(h * kv);  // final state only: slab h of [B, HV, K, V]
        noc.async_write_barrier();
        cbst.pop_front(kvs);
    }
}
