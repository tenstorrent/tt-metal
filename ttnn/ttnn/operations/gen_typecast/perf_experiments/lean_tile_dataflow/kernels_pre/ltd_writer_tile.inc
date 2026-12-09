        // ---- TILE branch (lean_tile_dataflow variants) ----
        // LTD_EP    1: endpoint split on every DRAM write (op baseline); 0: TensorAccessor address as is.
        // LTD_PRE   1: the block's segment table (NoC address, L1 offset, bytes) is built BEFORE cb_wait_front, so the
        //              address generation is off the reader -> compute -> writer serial chain; the last block is not
        //              flushed (the exit write barrier retires it).
        // LTD_STATE 1 (needs LTD_PRE): the first segment's NoC command (target xy, length, ctrl) is programmed with
        //              noc_async_write_one_packet_set_state before the data wait; after it only the two local
        //              addresses and the command go out (with_state), and every further segment that shares the
        //              target xy and length reuses that state.
        //              Raw-NoC justification: no dataflow helper exposes a pre-armed single-packet write; this is the
        //              stateful single-packet pair of dataflow_api.h, used on the 1-tile serial chain.
        // LTD_POSTED 1: posted writes + posted flush at exit (INFORMATION ONLY: no ack is awaited, so data may still
        //              be in flight to DRAM when the core reports done -- violates the op's BB-03 exit rule).
        constexpr uint32_t Wt = tensor_tile_cols;
        constexpr uint32_t Ht = tensor_tile_rows;
        constexpr bool skip_r = w_tail >= 1 && w_tail <= 16;
        constexpr bool skip_b = h_tail >= 1 && h_tail <= 16;
        constexpr bool posted = LTD_POSTED;
        const uint32_t end_tile = start_tile + core_tiles;
        gen_faces::TilePos tp = gen_faces::tile_pos<Wt, Ht>(start_tile);
#if LTD_EP
#define LTD_ADDR(a) ep.apply(a)
#else
#define LTD_ADDR(a) (a)
#endif
#if !LTD_PRE
        [[maybe_unused]] uint32_t last_extent = 0;
        for (uint32_t block_start = start_tile; block_start < end_tile; block_start += block_tiles) {
            const uint32_t extent = (end_tile - block_start < block_tiles) ? (end_tile - block_start) : block_tiles;
            {
                G6_ZONE("WRITE_WAIT_DATA");
                cb_wait_front(cb_output_tiles, extent);
            }
            G6_ZONE("WRITE_BLOCK");
            uint32_t l1 = get_read_ptr(cb_output_tiles);
            for (uint32_t t = 0; t < extent; ++t) {
                const uint32_t page = block_start + t;
#if LTD_NOWRITE
                (void)page;
#elif LTD_SPAN
                // One transfer per tile: [0, end of the last live face) (right-dead tiles also carry face 1 = padding).
                ltd_span<out_page_bytes, tile_hdr_bytes, face_bytes, skip_r, skip_b, Wt, Ht>(
                    tp, [&](uint32_t off, uint32_t bytes) {
                        noc_async_write_one_packet<true, posted>(
                            l1 + off, LTD_ADDR(output_accessor.get_noc_addr(page, off)), bytes);
                    });
#else
                gen_faces::for_live_segments<out_page_bytes, tile_hdr_bytes, face_bytes, skip_r, skip_b, Wt, Ht>(
                    tp, [&](uint32_t off, uint32_t bytes) {
                        noc_async_write_one_packet<true, posted>(
                            l1 + off, LTD_ADDR(output_accessor.get_noc_addr(page, off)), bytes);
                    });
#endif
                gen_faces::advance<Wt, Ht>(tp);
                l1 += out_page_bytes;
            }
#if LTD_LASTNF
            if (block_start + block_tiles >= end_tile) {  // last block: the exit barrier retires it, pop after
                last_extent = extent;
                break;
            }
#endif
            if constexpr (posted) {
                noc_async_posted_writes_flushed();
            } else {
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_output_tiles, extent);
        }
#else
        constexpr uint32_t kMaxSeg = 2 * block_tiles;  // at most 2 live segments per tile
        uint64_t seg_noc[kMaxSeg];
        uint32_t seg_off[kMaxSeg];
        uint32_t seg_bytes[kMaxSeg];
        uint32_t extent = 0;
        for (uint32_t block_start = start_tile; block_start < end_tile; block_start += block_tiles) {
            extent = (end_tile - block_start < block_tiles) ? (end_tile - block_start) : block_tiles;
            uint32_t n = 0;
            for (uint32_t t = 0; t < extent; ++t) {
                const uint32_t page = block_start + t;
                gen_faces::for_live_segments<out_page_bytes, tile_hdr_bytes, face_bytes, skip_r, skip_b, Wt, Ht>(
                    tp, [&](uint32_t off, uint32_t bytes) {
                        seg_noc[n] = LTD_ADDR(output_accessor.get_noc_addr(page, off));
                        seg_off[n] = t * out_page_bytes + off;
                        seg_bytes[n] = bytes;
                        ++n;
                    });
                gen_faces::advance<Wt, Ht>(tp);
            }
#if LTD_STATE
            noc_async_write_one_packet_set_state<posted>(seg_noc[0], seg_bytes[0]);
#endif
            {
                G6_ZONE("WRITE_WAIT_DATA");
                cb_wait_front(cb_output_tiles, extent);
            }
            G6_ZONE("WRITE_BLOCK");
            const uint32_t l1 = get_read_ptr(cb_output_tiles);
#if LTD_STATE
            noc_async_write_one_packet_with_state<posted>(l1 + seg_off[0], static_cast<uint32_t>(seg_noc[0]));
            uint32_t st_hi = static_cast<uint32_t>(seg_noc[0] >> 32);
            uint32_t st_bytes = seg_bytes[0];
            for (uint32_t i = 1; i < n; ++i) {
                const uint32_t hi = static_cast<uint32_t>(seg_noc[i] >> 32);
                if (hi != st_hi || seg_bytes[i] != st_bytes) {
                    noc_async_write_one_packet_set_state<posted>(seg_noc[i], seg_bytes[i]);
                    st_hi = hi;
                    st_bytes = seg_bytes[i];
                }
                noc_async_write_one_packet_with_state<posted>(l1 + seg_off[i], static_cast<uint32_t>(seg_noc[i]));
            }
#else
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_one_packet<true, posted>(l1 + seg_off[i], seg_noc[i], seg_bytes[i]);
            }
#endif
            if (block_start + block_tiles < end_tile) {  // not the last block: free the slot for compute
                if constexpr (posted) {
                    noc_async_posted_writes_flushed();
                } else {
                    noc_async_writes_flushed();
                }
                cb_pop_front(cb_output_tiles, extent);
            }
        }
#endif
        if constexpr (posted) {
            noc_async_posted_writes_flushed();
        } else {
            noc_async_write_barrier();
        }
#if !LTD_PRE && LTD_LASTNF
        if (last_extent != 0) {
            cb_pop_front(cb_output_tiles, last_extent);
        }
#endif
#if LTD_PRE
        if (core_tiles != 0) {
            cb_pop_front(cb_output_tiles, extent);  // last block, after the barrier (nobody waits on it)
        }
#endif
#undef LTD_ADDR
