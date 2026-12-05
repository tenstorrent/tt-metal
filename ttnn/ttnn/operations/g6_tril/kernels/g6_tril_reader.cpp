// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tril reader (NCRISC, NoC0). Regime store_route (op_design.md):
//   load_block         : block_tiles async page reads of the core's nonzero-list range, ONE barrier
//   mask_partial_block : zero the c - r > t positions of partial tiles in L1: all-zero faces by a
//                        NoC write from MEM_ZEROS_BASE (CT switch mask_face_noc_zero), partial faces
//                        by RISC stores over each face row's dropped tail
//   push               : one cb_push_back(block_tiles) per block (nominal; ring-wrap invariant)
// Refinement 2 CT switches (g6_tril_common.hpp): mask_split pushes the block as soon as it lands and
// masks + writes only its own (even-ordinal) partial faces, the writer doing the rest in parallel;
// read_trid retires and pushes tile by tile (the block still totals block_tiles pushed);
// reader_zero_pct writes the tail of the core's zero range after the first read barrier.
// BB-03: every write this RISC issues is barriered before it returns.
// Zero tiles are never read (rule 1). Raw dataflow for the page reads: no kernel_lib helper wraps
// an interleaved-page block read (op_design.md "Helpers considered and rejected").

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_tril_common.hpp"

using namespace g6tril;

// Zero the positions (r, c) with c - r > t of one bf16 tile (face order), per face:
//   kept whole  (every c - r <= t)  : untouched;
//   zero whole  (every c - r >  t)  : one NoC write of MEM_ZEROS_BASE over the face (no RISC stores;
//                                     MASK_FACE_NOC_ZERO) -- the caller barriers before the push;
//   partial                          : RISC stores over the dropped tail of each face row.
// Returns whether a NoC write was issued.
template <bool face_noc_zero>
FORCE_INLINE bool mask_partial_tile(uint32_t tile_addr, int32_t t) {
    bool issued = false;
    for (uint32_t f = 0; f < FACES_PER_TILE; ++f) {
        const int32_t tf = face_offset(t, f);
        const FaceClass c = face_class(tf);
        if (c == FaceClass::Kept) {
            continue;
        }
        const uint32_t face_addr = tile_addr + f * FACE_BYTES;
        if (face_noc_zero && c == FaceClass::Zero) {
            noc_async_write(MEM_ZEROS_BASE, get_noc_addr(face_addr), FACE_BYTES);
            issued = true;
            continue;
        }
        mask_partial_face(face_addr, tf);
    }
    return issued;
}

// read_trid: tile s of a block reads under trid 1 + s % (ZERO_FILL_TRID - 1) (tiles that share an id are
// retired together, which is only conservative); the reader's zero-page fill has its own id.
constexpr uint32_t ZERO_FILL_TRID = 0xF;
FORCE_INLINE uint32_t trid_of(uint32_t s) { return 1 + s % (ZERO_FILL_TRID - 1); }

// The reader's share of the core's zero-list range (reader_zero_pct), from its own zero page.
template <typename Accessor>
FORCE_INLINE void store_reader_zero_range(
    const Classification& cl, const Range& zr, uint32_t core, uint32_t zero_addr, const Accessor& out_acc) {
    if (zr.count == 0) {
        return;
    }
    if constexpr (read_trid) {
        noc_async_read_barrier_with_trid(ZERO_FILL_TRID);
    } else {
        noc_async_read_barrier();  // the zero-page fill (already retired if a block barrier ran)
    }
    RangeWalk<true> zw(cl, zr, core);
    for (uint32_t i = 0; i < zr.count; ++i) {
        noc_async_write_page(zw.page_id(), out_acc, zero_addr);
        zw.next();
    }
}

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(COMMON_ARG_ADDR);
    const int32_t d_eff = get_common_arg_val<int32_t>(COMMON_ARG_D_EFF);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(COMMON_ARG_OUT_ADDR);
    const uint32_t core = get_arg_val<uint32_t>(ARG_CORE_INDEX);

    constexpr auto in_args = TensorAccessorArgs<num_common_ct_args>();
    [[maybe_unused]] constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);
    [[maybe_unused]] const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    const Classification cl = classify(d_eff);
    const uint32_t n_nz = total_nz(cl);
    const Range nz = nz_core_range(n_nz, core);

    // The reader's zero share: its zero page is filled by local reads that ride the first block's read
    // barrier, and its zero writes are issued only after that barrier (they never contend with this
    // core's critical reads).
    constexpr bool reader_zeros = reader_zero_pct > 0;
    const Range rzr =
        reader_zeros ? reader_zero_part(core_range(tensor_h_tiles * tensor_w_tiles - n_nz, core)) : Range{0, 0};
    uint32_t zero_addr = 0;
    if (reader_zeros && rzr.count > 0) {
        zero_addr = get_write_ptr(cb_reader_zero_tile);
        const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
        if constexpr (read_trid) {
            noc_async_read_set_trid(ZERO_FILL_TRID);
        }
        for (uint32_t off = 0; off < tile_bytes; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros_noc, zero_addr + off, MEM_ZEROS_SIZE);
        }
        if constexpr (read_trid) {
            noc_async_read_set_trid(0);
        }
    }
    bool zeros_issued = !(reader_zeros && rzr.count > 0);

    if (nz.count > 0) {
        RangeWalk<false> walk(cl, nz, core);
        uint32_t remaining = nz.count;
        while (remaining > 0) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            if constexpr (mask_split) {
                noc_async_writes_flushed();  // this RISC's face writes out of a slot leave before it is refilled
            }

            // load_block
            cb_reserve_back(cb_input_tiles, block_tiles);
            const uint32_t base = get_write_ptr(cb_input_tiles);
            const RangeWalk<false> block_start = walk;
            for (uint32_t s = 0; s < extent; ++s) {
                if constexpr (read_trid) {
                    noc_async_read_set_trid(trid_of(s));
                }
                noc_async_read_page(walk.page_id(), in_acc, base + s * tile_bytes);
                walk.next();
            }
            if constexpr (read_trid) {
                noc_async_read_set_trid(0);
            } else {
                noc_async_read_barrier();
            }

            RangeWalk<false> mw = block_start;
            bool zero_writes = false;
            for (uint32_t s = 0; s < extent; ++s) {
                if constexpr (read_trid) {
                    noc_async_read_barrier_with_trid(trid_of(s));
                }
                const int32_t k = mw.k();
                const bool partial = k > cl.k_full_max;
                const uint32_t slot = base + s * tile_bytes;
                if constexpr (mask_split) {
                    // push as soon as the tile landed; the writer's faces are masked in parallel with ours
                    if constexpr (read_trid) {
                        cb_push_back(cb_input_tiles, 1);
                    } else if (s == 0) {
                        cb_push_back(cb_input_tiles, block_tiles);
                    }
                    if (!zeros_issued) {
                        store_reader_zero_range(cl, rzr, core, zero_addr, out_acc);
                        zeros_issued = true;
                    }
                    if (partial) {
                        write_partial_tile_share<0>(out_acc, mw.page_id(), slot, cl.d - TILE_DIM_I * k);
                    }
                } else {
                    // mask_partial_block
                    if (partial) {
                        zero_writes |= mask_partial_tile<mask_face_noc_zero>(slot, cl.d - TILE_DIM_I * k);
                    }
                    if constexpr (read_trid) {
                        if (zero_writes) {
                            noc_async_write_barrier();
                            zero_writes = false;
                        }
                        cb_push_back(cb_input_tiles, 1);
                    }
                }
                mw.next();
            }

            if constexpr (!mask_split) {
                if (zero_writes) {
                    noc_async_write_barrier();  // face zeros landed in the slots before the writer sees them
                }
            }
            if constexpr (read_trid) {
                cb_push_back(cb_input_tiles, block_tiles - extent);  // nominal block total (ring wrap)
            } else if constexpr (!mask_split) {
                cb_push_back(cb_input_tiles, block_tiles);
            }
            if (!zeros_issued) {
                store_reader_zero_range(cl, rzr, core, zero_addr, out_acc);
                zeros_issued = true;
            }
            remaining -= extent;
        }
    }

    if (!zeros_issued) {
        store_reader_zero_range(cl, rzr, core, zero_addr, out_acc);
    }
    noc_async_write_barrier();  // BB-03: every write this RISC issued has landed
}
