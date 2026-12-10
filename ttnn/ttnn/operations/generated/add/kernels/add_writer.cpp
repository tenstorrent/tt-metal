// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add writer (store_block): cb_out_tiles to this cluster's contiguous page range of out. Writer hart w of W
// writes cluster-local tiles w, w+W, ... (W divides C).
//
// Implicit sync: one write tagged NocOptions::TXN_ID per ring entry; the DM0 interrupt handler acks the
// entry once it has left, so there is no wait, barrier or pop.
//
// ADD_BROADCAST (regime broadcast_resident_operand, every broadcast): per block of the walk (add_broadcast.hpp), the
// block's rows x chunk_tiles pages of out, row by row; writer hart w of W takes the entries w, w+W, ... (W
// divides C, which divides chunk_tiles).
//
// ADD_SHARDED (regime sharded_in_place): the cluster's whole shard, num_tiles tiles (add_shard.hpp). With
// ADD_OUT_BORROWED the ring is the result's resident shard, which the NEOs packed in place: this kernel (one
// thread) only retires the entries, explicit sync, no NoC transfer. With ADD_OUT_BATCHED (host knob
// IN_PLACE_BATCH_STREAM) one explicit-sync thread writes each NEO's share through the accessor as soon as it is
// packed, one barrier at the end (add_shard::write_batched). Otherwise writer hart w of W writes the shard
// tiles w, w+W, ... to their pages of out through the accessor, implicit sync as above.
//
// ADD_VALID_ROWS (regime valid_rows, W = C; add_valid_rows.hpp): hart w scatters each packed pseudo-tile of NEO w to
// the two h-row pieces of each of its P pages, explicit sync, every write tagged with a user trid.
// ADD_TILIZE (regime row_major_tilize, add_tilize.hpp): the units' tiles to the result's tile pages; with ADD_UNTILIZE
// (a row-major result) the compute kernel untilizes each unit into one cb_out_rows entry and this kernel
// (explicit sync, listed in its disable_dfb_implicit_sync_for) writes the entry's valid rows to the result's row pages
// (add_tilize::write_rows), every write tagged with the user transaction id 0. With ADD_ROWS_DIRECT (no column operand)
// the NEO adds pseudo-tiles and this kernel scatters the rows of cb_out_tiles' entries the same way.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#if defined(ADD_BROADCAST)
#include "add_broadcast.hpp"
#endif
#if defined(ADD_SHARDED)
#include "add_shard.hpp"
#endif
#if defined(ADD_VALID_ROWS)
#include "add_valid_rows.hpp"
#endif
#if defined(ADD_TILIZE)
#include "add_tilize.hpp"
#endif

namespace {

// The drain of cb_out_tiles with a bounded number of writes in flight (host knob WRITE_INFLIGHT, CT arg write_inflight
// = Q), on regimes interleaved_stream, number_operand and broadcast_resident_operand.
//
// Q = 0: implicit sync, one tagged write per entry; the DM0 interrupt handler acks an entry once its write has left L1.
// Nothing bounds how many of the hart's writes have left L1 and not landed: on a long call in DRAM the result's pages
// are packed faster than DRAM takes them, and the writes queue at the DRAM NIUs without bound (Qwen's vision residual,
// [1,1,12288,1024], 12,288 tiles on 32 clusters, is such a call).
//
// Q > 0: explicit sync (the host lists cb_out_tiles in the writer's disable_dfb_implicit_sync_for). The hart drains its
// entries in groups of up to G of one ring counter (G = the NEO's handshake quantum, so a group is what the NEO pushed
// at once; a NEO's last group may be short). Group k's writes are tagged with user transaction id k % Q, and group
// k - Q must have landed (its barrier) before group k is issued: at most Q groups of the hart are in flight. An entry
// is popped once its write has left L1, as the interrupt handler acks it under implicit sync, so the window costs no
// ring depth. Where the hart has one counter (TCS = C / W = 1) a group is popped only after the next one is issued, so
// its departure overlaps that issue as it does under implicit sync; with several counters the API waits on the current
// counter only, which steps at each pop, so a group is flushed and popped before the next counter's is awaited.
// The readers of these regimes use implicit sync (the rings' own ids, 8 and up): no read shares a user id, which a
// barrier would otherwise wait for as well.
//
// With one counter (TCS = 1) a group's first write is primed before the hart waits for the
// group: the page's NoC address and the command buffer's MISC, VCs, id, destination and length are written while the
// NEO is still packing, and after the wake only the source slot and the issue remain (prime_write / issue_primed: the
// registers ncrisc_noc_fast_write<use_trid> writes, and its software counts). The rest of a group goes through the Noc
// API. Raw NoC registers instead of Noc::async_write<NocOptions::TXN_ID>: it has no form that sets a write up
// ahead of its source being ready and issues it with the source alone, so its set-up (the page address through the
// accessor, nine registers) would stand between the wake and the issue. A drain with several counters (TCS > 1) is
// not primed.
template <uint32_t Q, uint32_t TCS>
struct BoundedDrain {
    static_assert(Q <= 8, "write_inflight: the user transaction ids are 0 .. 7");
    uint32_t groups = 0;     // groups issued
    uint32_t pos = 0;        // TCS = 1: entries issued, so the next one's slot of the counter is pos % depth
    uint32_t held = 0;       // TCS = 1: entries of the last group issued, not yet popped
    uint32_t held_trid = 0;  // ... and their id
    uint32_t base = 0;       // TCS = 1: the counter's first slot (NoC address), its slot stride and depth
    uint32_t stride = 0;
    uint32_t depth = 0;

    // g entries at the front of the current counter; entry e of them goes to page page_of(e)
    template <class Ring, class Acc, class PageOf>
    void group(const Noc& noc, Ring& ring, const Acc& acc, uint32_t g, PageOf&& page_of) {
        if constexpr (Q == 0) {
            for (uint32_t e = 0; e < g; ++e) {
                noc.async_write<NocOptions::TXN_ID>(ring, acc, {}, {.page_id = page_of(e)});
            }
        } else {
            const uint32_t bytes = ring.get_entry_size();
            const NocOptVals opt = {.trid = groups % Q};
            if (groups >= Q) {
                noc.async_write_barrier<NocOptions::TXN_ID>(opt);  // group k - Q has landed
            }
            if constexpr (TCS == 1) {
                if (groups == 0) {
                    base = noc_l1(ring.get_read_ptr());
                    stride = bytes * ring.get_consumer_stride_tiles();
                    depth = ring.get_local_num_entries();
                }
                // the group's first write is primed before the wait (its page's NoC address, the
                // command buffer's MISC / VCs / id / length / destination), so the wake is followed by the source
                // address and the issue alone. The rest of the group goes through the Noc API.
                const uint32_t slot0 = base + (pos % depth) * stride;
                prime_write(noc.get_noc_id(), acc.get_noc_addr(page_of(0), 0, noc.get_noc_id()), bytes, opt.trid);
                ring.wait_front(held + g);
                issue_primed(noc.get_noc_id(), slot0, bytes);
                for (uint32_t e = 1; e < g; ++e) {
                    const uint32_t slot = base + ((pos + e) % depth) * stride;
                    noc.async_write<NocOptions::TXN_ID>(
                        CoreLocalMem<uint32_t>(slot), acc, bytes, {}, {.page_id = page_of(e)}, opt);
                }
                pos += g;
                release(noc, ring);
                held = g;
                held_trid = opt.trid;
            } else {
                ring.wait_front(g);
                const uint32_t step = bytes * ring.get_consumer_stride_tiles();
                for (uint32_t e = 0; e < g; ++e) {
                    noc.async_write<NocOptions::TXN_ID>(
                        ring, acc, bytes, {.offset_bytes = e * step}, {.page_id = page_of(e)}, opt);
                }
                noc.async_writes_flushed<NocOptions::TXN_ID>(opt);  // the group has left L1: its entries are free
                ring.pop_front(g);
            }
            ++groups;
        }
    }

    // the writes still in flight land before the kernel returns (the firmware waits for implicit-sync writes only)
    template <class Ring>
    void finish(const Noc& noc, Ring& ring) {
        if constexpr (Q > 0) {
            if constexpr (TCS == 1) {
                release(noc, ring);
            }
            for (uint32_t t = 0; t < Q && t < groups; ++t) {
                noc.async_write_barrier<NocOptions::TXN_ID>({.trid = t});
            }
        }
    }

private:
    // the registers ncrisc_noc_fast_write<use_trid> (NoC API v2) writes for a unicast non-posted write, all but the
    // source address
    static inline __attribute__((always_inline)) void prime_write(
        uint8_t noc, uint64_t dst, uint32_t bytes, uint32_t trid) {
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MISC_REG_OFFSET / 8, CMD_BUF_MISC_WRITE_TRANS);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8, NOC_UNICAST_WRITE_VC);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_WR_RESP_VC);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_TR_ID_REG_OFFSET / 8, trid);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, (uint32_t)dst);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf,
            TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_COORD_REG_OFFSET / 8,
            (uint32_t)(dst >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8, bytes);
        (void)noc;
    }
    static inline __attribute__((always_inline)) void issue_primed(uint8_t noc, uint32_t src, uint32_t bytes) {
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8, src);
        __builtin_riscv_ttrocc_cmdbuf_issue_trans(write_cmd_buf);
        // the software counts ncrisc_noc_fast_write keeps (non-posted, one destination)
        const uint32_t packets =
            bytes / NOC_OVERLAY_MAX_BYTES_IN_PACKET + ((bytes % NOC_OVERLAY_MAX_BYTES_IN_PACKET) ? 1 : 0);
        noc_nonposted_writes_num_issued[noc] += packets;
        noc_nonposted_writes_acked[noc] += packets;
    }
    static uint32_t noc_l1(uint32_t addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
        if (addr >= MEM_L1_UNCACHED_BASE) {
            addr -= MEM_L1_UNCACHED_BASE;  // the NoC addresses the cached view of L1
        }
#endif
        return addr;
    }

    // TCS = 1: the held group, once it has left L1
    template <class Ring>
    void release(const Noc& noc, Ring& ring) {
        if (held) {
            noc.async_writes_flushed<NocOptions::TXN_ID>({.trid = held_trid});
            ring.pop_front(held);
            held = 0;
        }
    }
};

#if defined(ADD_LEAN_OUT)
// The lean writer: cb_out_tiles of the stream path without the DataflowBuffer object (its
// constructor's dfb_ensure_ready: uncached loads before the first write's prime), one counter a hart (TCS = 1). The
// counter and slots are the firmware's (g_dfb_interface): the hart is still the ring's bound consumer. The NEO's pack
// firmware reset the counter at the NEO's start, and a counter is balanced at the end of every program, so a wait
// before that reset reads an empty ring.
// It pauses between polls of the counter (as DM0's wait for the kernels does). The host takes it together with the
// reversed operand rings (ADD_REV_RING): alone it does not pay. Bypasses DataflowBuffer, which has no form without
// dfb_ensure_ready.
struct LeanOut {
    uint32_t ptr = 0, entry = 0, stride_tiles = 1;
    uint8_t tensix = 0, tc = 0;
    LeanOut() {
        const LocalDFBInterface& r = g_dfb_interface[dfb::cb_out_tiles];
        const DFBTCSlot& s = r.tc_slots[r.tc_idx];
        ptr = s.ptr;
        entry = static_cast<uint32_t>(r.entry_size) << cb_addr_shift;
        stride_tiles = r.stride_size / r.entry_size;
        tensix = dfb::get_tensix_id(s.packed_tile_counter);
        tc = dfb::get_counter_id(s.packed_tile_counter);
    }
    uint32_t get_read_ptr() const { return ptr; }
    uint32_t get_entry_size() const { return entry; }
    uint16_t get_consumer_stride_tiles() const { return static_cast<uint16_t>(stride_tiles); }
    uint32_t get_local_num_entries() const { return overlay::fast_llk_intf_get_capacity(tensix, tc); }
    void wait_front(uint16_t n) const {
        while (overlay::fast_llk_intf_get_occupancy(tensix, tc) < n) {
            // a pause between polls of the tile counter (as DM0's wait for the kernels does)
            for (uint32_t i = 0; i < 4; i++) {
                asm volatile("nop; nop; nop; nop; nop");
            }
        }
    }
    void pop_front(uint16_t n) const { overlay::fast_llk_intf_inc_acked(tensix, tc, n); }
};
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t W = get_arg(args::writer_threads);

#if !defined(ADD_TILIZE) && !defined(ADD_LEAN_OUT)
    DataflowBuffer cb_out_tiles(dfb::cb_out_tiles);
#endif
    Noc noc;
    [[maybe_unused]] const auto acc_out = TensorAccessor(tensor::out);
    const uint32_t w = get_my_thread_id();

#if defined(ADD_TILIZE)
    const add_tilize::Units units{
        get_arg(args::tz_units), get_arg(args::tz_chunks), get_arg(args::tz_cw), get_arg(args::tz_Ht),
        get_arg(args::tz_Wt)};
#if defined(ADD_UNTILIZE) || defined(ADD_ROWS_DIRECT)
    // store_block of a row-major result: the unit's rows scattered to the result's pages (explicit
    // sync, tagged); hart w of W takes NEOs w, w+W, .... Tilize mode: one cb_out_rows entry per unit, untilized by the
    // NEO; direct mode: the unit's cw pseudo-tiles of cb_out_tiles (add_tilize.hpp, Slots).
#if defined(ADD_ROWS_DIRECT)
    DataflowBuffer cb_out_rows(dfb::cb_out_tiles);
    const uint32_t tile_bytes = cb_out_rows.get_entry_size();
#else
    DataflowBuffer cb_out_rows(dfb::cb_out_rows);
    constexpr uint32_t tile_bytes = 0;
#endif
    const uint32_t H = get_arg(args::tz_H);
    const uint32_t Wd = get_arg(args::tz_W);
    add_tilize::write_rows(
        noc,
        cb_out_rows,
        acc_out,
        units,
        add_tilize::RowGeometry{H, Wd, get_arg(args::tz_o_page_elems), get_arg(args::tz_o_elem_bytes), H, Wd},
        get_arg(args::start_round),
        get_arg(args::num_rounds),
        get_arg(args::compute_threads),
        w,
        W,
        tile_bytes,
        get_arg(args::tz_push),
        add_tilize::BankRuns{get_arg(args::tz_banks), get_arg(args::tz_pages)});
#else
    // store_block, regime row_major_tilize (add_tilize.hpp): the units' tiles in the order the NEOs pack them, tile j
    // of round q's NEO t as entry j*C + t of the round; hart w of W takes NEOs w, w+W, ... (W divides C)
    DataflowBuffer cb_out_tiles(dfb::cb_out_tiles);
    add_tilize::for_each_tile(
        units,
        get_arg(args::start_round),
        get_arg(args::num_rounds),
        get_arg(args::compute_threads),
        w,
        W,
        [&](uint32_t page) { noc.async_write<NocOptions::TXN_ID>(cb_out_tiles, acc_out, {}, {.page_id = page}); });
#endif
#elif defined(ADD_BROADCAST)
    const uint32_t Ht = get_arg(args::Ht);
    const uint32_t Wt = get_arg(args::Wt);
    const uint32_t chunk_tiles = get_arg(args::chunk_tiles);
#if defined(ADD_RESIDENT_IMAGES)
    // the walk's image order has the resident group innermost: the result's own image comes from its walk (o_img_s*)
    ADD_IMAGE_WALK(o_walk, o);
#endif
    // one entry a group, in the order the NEOs pack them (entry j of a row is NEO j % C's)
    BoundedDrain<get_arg(args::write_inflight), get_arg(args::compute_threads) / W> drain;
    add_broadcast::for_each_block(
        get_arg(args::start_unit),
        get_arg(args::num_units),
        Ht,
        get_arg(args::n_chunks),
        chunk_tiles,
        ADD_RES_ROWS(),
        [&](const add_broadcast::Block& blk) {
            // store_block
#if defined(ADD_RESIDENT_IMAGES)
            const uint32_t o_img = o_walk.operand_image(blk.image);
#else
            const uint32_t o_img = blk.image;
#endif
            for (uint32_t i = 0; i < blk.rows; ++i) {
#if defined(ADD_RESIDENT_IMAGES)
                const uint32_t page = (o_walk.row_image(o_img, i) * Ht + blk.ht0) * Wt + blk.col0;
#else
                const uint32_t page = (o_img * Ht + blk.ht0 + i) * Wt + blk.col0;
#endif
                for (uint32_t j = w; j < chunk_tiles; j += W) {
                    if constexpr (get_arg(args::write_inflight) == 0) {
                        noc.async_write<NocOptions::TXN_ID>(cb_out_tiles, acc_out, {}, {.page_id = page + j});
                    } else {
                        drain.group(noc, cb_out_tiles, acc_out, 1, [&](uint32_t) { return page + j; });
                    }
                }
            }
        });
    drain.finish(noc, cb_out_tiles);
#elif defined(ADD_SHARDED)
    // store_block: the whole shard, retired in place or streamed
    const uint32_t num_tiles = get_arg(args::num_tiles);
#if defined(ADD_OUT_BORROWED)
    add_shard::retire_consumed(cb_out_tiles, num_tiles, get_arg(args::compute_threads), W);
#elif defined(ADD_OUT_BATCHED)
    add_shard::write_batched(
        noc,
        cb_out_tiles,
        acc_out,
        num_tiles,
        get_arg(args::compute_threads),
        get_arg(args::row0),
        get_arg(args::col0),
        get_arg(args::shard_cols),
        get_arg(args::Wt));
#else
    add_shard::for_each_page(
        num_tiles,
        w,
        W,
        get_arg(args::row0),
        get_arg(args::col0),
        get_arg(args::shard_cols),
        get_arg(args::Wt),
        [&](uint32_t page) { noc.async_write<NocOptions::TXN_ID>(cb_out_tiles, acc_out, {}, {.page_id = page}); });
#endif
#elif defined(ADD_VALID_ROWS)
    {
        // regime valid_rows (W = C): hart w scatters NEO w's packed pseudo-tiles to the result's valid rows
        // (add_valid_rows.hpp), explicit sync, every write tagged with a user trid; the padding is never written
        constexpr uint32_t C = get_arg(args::compute_threads);
        ADD_VR_WALK(walk, w);
        add_vr::write<C, get_arg(args::vr_depth), get_arg(args::vr_inflight), get_arg(args::vr_fast) != 0,
                      get_arg(args::vr_runs_out) != 0, get_arg(args::vr_page_step_out)>(noc, cb_out_tiles, acc_out, walk);
    }
#else
    // cluster-local tile i is page start_id + i * page_stride (see the reader). The cluster's range is derived from its
    // logical coordinates where the host dealt equal counts over a rectangle of clusters (derive_start, as in the
    // readers), else the runtime args: the two uncached runtime-arg loads would stand before the first write's prime
    // on the cluster served last.
    uint32_t num_tiles, start_id;
    if constexpr (get_arg(args::derive_start) != 0) {
        num_tiles = get_arg(args::derive_tiles);
        start_id = ((get_absolute_logical_y() - get_arg(args::derive_y0)) * get_arg(args::derive_gw) +
                    (get_absolute_logical_x() - get_arg(args::derive_x0))) *
                   get_arg(args::derive_step);
    } else {
        num_tiles = get_arg(args::num_tiles);
        start_id = get_arg(args::start_id);
    }
    constexpr uint32_t page_stride = get_arg(args::page_stride);  // CT: 1 or NB
    constexpr uint32_t Q = get_arg(args::write_inflight);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t G = get_arg(args::write_group);  // the NEO's handshake quantum (sync_tiles)
    constexpr uint32_t TCS = C / W;                     // this hart's ring counters: NEOs w, w+W, ...
    static_assert(Q > 0 || G == 1, "implicit sync steps to the next NEO at every entry");
    BoundedDrain<Q, TCS> drain;
#if defined(ADD_LEAN_OUT)
    static_assert(Q > 0 && TCS == 1, "lean out: one counter a hart, bounded drain");
    LeanOut cb_out_tiles;
#else
    if constexpr (Q == 0) {
        // implicit sync: one tagged write per entry, the hart's tiles w, w+W, ... in pop order
        for (uint32_t i = w, page = start_id + w * page_stride; i < num_tiles; i += W, page += W * page_stride) {
            noc.async_write<NocOptions::TXN_ID>(cb_out_tiles, acc_out, {}, {.page_id = page});
        }
    }
#endif
    // round q: the q-th group of each of the hart's NEOs, in pop order. NEO t's j-th tile is cluster tile t + j*C. A
    // NEO of a higher index has no more tiles than a lower one, so the first NEO without a q-th group ends the run.
    for (uint32_t q = 0, more = Q > 0; more; ++q) {
        more = 0;
        for (uint32_t m = 0; m < TCS; ++m) {
            const uint32_t t = w + m * W;
            const uint32_t n = num_tiles / C + (t < num_tiles % C ? 1u : 0u);
            if (n <= q * G) {
                break;
            }
            const uint32_t g = n - q * G < G ? n - q * G : G;
            drain.group(noc, cb_out_tiles, acc_out, g, [&](uint32_t e) {
                return start_id + (t + (q * G + e) * C) * page_stride;
            });
            more = 1;
        }
    }
    drain.finish(noc, cb_out_tiles);
#endif
    // Firmware waits for the tagged writes to land when the kernel returns. Hand the tag back (see reader).
    noc_async_write_set_trid(0, noc.get_noc_id());
}
