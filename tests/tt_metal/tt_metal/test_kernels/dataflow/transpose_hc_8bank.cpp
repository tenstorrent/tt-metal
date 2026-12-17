// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version: named args, a DataflowBuffer binding "out" (producer), a tensor binding "src_tensor" and, when
// MISALIGNED_SCRATCH is defined, a scratchpad binding "scratch" used to realign DRAM reads. Referenced only by
// test_transpose_hc.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include <cstdint>

// tile index to address
inline uint32_t TADDR(uint32_t ti) { return ti << 11; }

void kernel_main() {
    const uint32_t W = get_arg(args::W);
    const uint32_t H = get_arg(args::H);
    const uint32_t C = get_arg(args::C);
    const uint32_t HW = get_arg(args::HW);
    const uint32_t N = get_arg(args::N);
    const uint32_t CHW = get_arg(args::CHW);

    constexpr uint32_t tile_elements = 32U;
    const uint32_t WT = W / tile_elements;                       // number of tiles in W
    const uint32_t HT = H / tile_elements;                       // number of tiles in H
    const uint32_t CT = C / tile_elements;                       // number of tiles in C
    const uint32_t HTWT = HW / (tile_elements * tile_elements);  // product of HT*WT
    const uint32_t HW2 = HW * 2U;                                // HW stride in bytes, * 2U since FP16
    const uint32_t CHW2 = CHW * 2U;                              // batch stride in bytes, *2U since FP16

    constexpr uint32_t subtile_elements = 16U;
    constexpr uint32_t SUBTILE_LINE_BYTES = subtile_elements * 2U;  // FP16 is 2 bytes
    constexpr uint32_t subtile_size_bytes = subtile_elements * SUBTILE_LINE_BYTES;
    constexpr uint32_t tile_size_bytes = tile_elements * tile_elements * 2U;  // * 2U since FP16 is 2 bytes

    constexpr uint32_t ALIGNMENT = get_arg(args::alignment);
    constexpr uint32_t ALIGNMENT_MASK = ALIGNMENT - 1U;
    constexpr bool MISALIGNED = ALIGNMENT > SUBTILE_LINE_BYTES;

#ifdef MISALIGNED_SCRATCH
    // Intermediate L1 buffer of ALIGNMENT bytes; the host binds it only when the DRAM alignment exceeds a subtile line.
    Scratchpad<uint8_t> intermed_scratch(scratch::scratch);
#endif

    constexpr uint32_t onetile = 1U;
    Noc noc;
    DataflowBuffer dfb_out(dfb::out);
    const auto s0 = TensorAccessor(tensor::src_tensor);

    // The original tensor shape is [N, C, H, W]
    // It is laid out in memory as addr = W + ShapeW * H + ShapeW * ShapeH * C + ShapeW * ShapeH * ShapeC * N

    // This will be converted to a tensor shape of [N, H, C, W]
    // With memory laid out as addr = W + ShapeW * C + ShapeW * ShapeC * H + ShapeW * ShapeC * ShapeH * N
    // Thus we loop over N, H, C, W to produce a linear incremented output address
    uint64_t batch_offset = 0;
    for (uint32_t n = 0U; n < N; ++n) {
        uint32_t htWT = 0U;
        for (uint32_t h = 0U; h < H; ++h) {
            uint32_t ctoffs = 0U;
            for (uint32_t ct = 0U; ct < CT; ++ct) {
                for (uint32_t wt = 0U; wt < WT; ++wt) {
                    // what is the source address for the current tile?
                    // c32 = intra-C-tile loop
                    // every 32 C's acquire a new output tile address
                    //    DPRINT("8B h={} ct={} wt={} W={} HW2={}\n", h, ct, wt, W, HW2);

                    dfb_out.reserve_back(onetile);

                    // byte offset into the reserved output entry
                    uint32_t dest_offset = 0U;
                    uint32_t cSubtileOffs = 0U;

                    // loop over the 4 sub tiles of each tile
                    for (uint32_t sub = 0U; sub < 4U; ++sub) {
                        uint32_t c16offs = cSubtileOffs;
                        for (uint32_t c16 = 0U; c16 < 16U; ++c16) {
                            // In this loop sub, c16 are source subtile, c16
                            // dest in this loop is varying h implicitly via dest address increment

                            // Dest is HCW
                            // We are iterating over it as H Ct Wt-tiles
                            // intra-tile FC16 for F going over 4-subtiles
                            // the source address is (bytes):
                            // src_addr = c*HW2 + (ht*Wt + wt)*tile_size_bytes + sub*subtile_size_bytes + (h16*16 +
                            // w16)*2 we have 512 bytes per subtile and 32 bytes per subtile row of 16 elems note that
                            // dest h is decomposed as h = ht+h32 and htWT is incremented by WT in the outer H loop
                            const uint32_t h32 = static_cast<uint32_t>(h & (tile_elements - 1U));

                            // subtiles are ordered like this:
                            // 0 1
                            // 2 3
                            // So this will offset the address by a sub tile size for tiles 1 and 3
                            // if intra-tile source h is >= 16, add 2*512 to subtile offset
                            const uint32_t sub_src_offs =
                                (sub & 0x1U) * subtile_size_bytes + (h32 / subtile_elements) * 2U * subtile_size_bytes;

                            // below we only use the lower 4 bits out of 5-bit range for h, shift by 5 because 2 bytes
                            // per element
                            const uint32_t src_offs = ctoffs + c16offs + TADDR(htWT + wt) + sub_src_offs +
                                                      ((h32 & (subtile_elements - 1U)) * tile_elements);
                            const uint64_t bsrc_offs = batch_offset + src_offs;
                            const uint32_t batch_itile = static_cast<uint32_t>(bsrc_offs / tile_size_bytes);
                            const uint32_t rem = static_cast<uint32_t>(bsrc_offs & (tile_size_bytes - 1U));

                            [[maybe_unused]] const uint64_t banked_addr = s0.get_noc_addr(batch_itile) + rem;

                            if (MISALIGNED) {
#ifdef MISALIGNED_SCRATCH
                                // if banked addr and dest addr don't share alignment then we need to read to the
                                // intermediate buffer and then copy it to the correct location
                                const uint32_t banked_alignment =
                                    static_cast<uint32_t>(banked_addr & static_cast<uint64_t>(ALIGNMENT_MASK));
                                const uint32_t dest_l1 = dfb_out.get_write_ptr() + dest_offset;
                                if ((dest_l1 & ALIGNMENT_MASK) != banked_alignment) {
                                    // we write to the top of the intermediate buffer as that's aligned, and we read
                                    // from the closest aligned source address: if source is not aligned to ALIGNMENT
                                    // then we go to the nearest address that is aligned and copy from there
                                    noc.async_read(
                                        s0,
                                        intermed_scratch,
                                        ALIGNMENT,
                                        {.page_id = batch_itile, .offset_bytes = rem - banked_alignment},
                                        {});
                                    // need the barrier to ensure that we can copy from the intermediate buffer
                                    noc.async_read_barrier();
                                    // if source is not aligned to ALIGNMENT then we need to skip forward by the amount
                                    // needed to align to get to the correct data
                                    uint8_t* dest_tr0_l1_ptr = reinterpret_cast<uint8_t*>(dest_l1);
                                    const auto scratch_lock =
                                        intermed_scratch.scoped_lock(banked_alignment, SUBTILE_LINE_BYTES);
                                    for (uint32_t b = 0; b < SUBTILE_LINE_BYTES; ++b) {
                                        dest_tr0_l1_ptr[b] = intermed_scratch[banked_alignment + b];
                                    }
                                } else {
                                    // this starts async NOC dma from DRAM to the output buffer
                                    noc.async_read(
                                        s0,
                                        dfb_out,
                                        SUBTILE_LINE_BYTES,
                                        {.page_id = batch_itile, .offset_bytes = rem},
                                        {.offset_bytes = dest_offset});
                                }
#endif
                            } else {
                                noc.async_read(
                                    s0,
                                    dfb_out,
                                    SUBTILE_LINE_BYTES,
                                    {.page_id = batch_itile, .offset_bytes = rem},
                                    {.offset_bytes = dest_offset});
                            }

                            // the output address is just linearly incremented
                            dest_offset += SUBTILE_LINE_BYTES;
                            c16offs += HW2;
                        }
                        // subtiles are ordered like this:
                        // 0 1
                        // 2 3
                        // Here we offset C by 16 starting with subtile=2
                        if (sub == 1U) {  // after we are done with subtile 1, increment for sub=2
                            cSubtileOffs += (HW2 * subtile_elements);  // 16*HWbytes, which is subtile vertical size
                        }
                    }  // sub<4

                    // block on all outstanding noc DMA requests to complete
                    noc.async_read_barrier();

                    // notifies the unpacker that the buffer is populated
                    dfb_out.push_back(onetile);
                }
                // since src_addr for c term is ShapeW * ShapeH * C,
                // We increment C Offset by HW2 * tile_elements
                ctoffs += HW2 * tile_elements;
            }  // ct loop
            // multiplication-free computation of ht*WT, since ht = h/32
            // since last h of tile increment source address W size
            if ((h & (tile_elements - 1U)) == tile_elements - 1U) {
                htWT += WT;
            }
        }  // h < H loop
        batch_offset += CHW2;  // increment for N which is the same for the source and destination address
    }  // n<N loop
}
