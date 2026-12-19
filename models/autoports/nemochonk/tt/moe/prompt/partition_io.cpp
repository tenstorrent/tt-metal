// SPDX-License-Identifier: Apache-2.0
// Four contiguous W1 or three W2 columns per bank. A W2 reader releases
// latent group g+lead only after consuming every W1 column of group g.
// This provides backpressure in both directions without a global barrier.
#include "api/dataflow/dataflow_api.h"
#ifdef NEMO_SLOT_REUSE
#include "slot_order.hpp"
#endif
#include "sum_panels.hpp"
#ifdef NEMO_LANE_PLAN
#include "lane_plan.hpp"
#endif
#include "ckernel.h"
#include "ckernel_defs.h"

#include "events.hpp"
#if defined(NEMO_HANDOFF_CB) || defined(NEMO_PEER_LOW)
#include "plane_transfer.hpp"
#endif
#if NEMO_SHORT_ROUTE >= 2
#include "short_routes.hpp"
#endif
#ifdef MOE_PAYLOAD
#include "projection_io.hpp"
#ifdef NEMO_GATE_READERS
#include "route_rows.hpp"
#endif
#ifdef NEMO_OVERLAP_SUM
#include "weighted_io.hpp"
#endif
#endif
constexpr uint32_t k = get_compile_time_arg_val(0);
constexpr uint32_t capacity = get_compile_time_arg_val(1);
constexpr uint32_t rows = get_compile_time_arg_val(2);
constexpr uint32_t lead = MOE_AHEAD;
#ifdef MOE_PAYLOAD
// CB16 shares the projection tiles in CB27. W1 outputs use the whole
// buffer. After projection W2 keeps one immutable column above its ring.
#if NEMO_SHORT_ROUTE >= 4
constexpr uint32_t tile_bytes = 98304;
#elif defined(NEMO_PROJECTION_AHEAD)
constexpr uint32_t tile_bytes = 393216;
#else
constexpr uint32_t tile_bytes = 196608;
#endif
constexpr uint32_t ring = tile_bytes / (4 * MOE_GROUP * 64), readers = 96 / k;
#ifdef NEMO_TILIZE_LATENT
// All the projected columns are in DRAM. CB16 on W2 can therefore
// use the entire former CB27 region for a rolling three-tile output.
constexpr uint32_t latent_ring = tile_bytes / (3 * MOE_GROUP * 64);
#ifdef NEMO_SHORT_LIST
static_assert(rows == 128 && NEMO_SHORT_LIST == 2 && latent_ring == 32 && ring == 24 && lead == 8);
#else
static_assert(latent_ring == 32 && ring == 24 && lead == 8 && rows == prompt_rows::local);
#endif
static_assert(NEMO_LANE_PLAN == 3 && !MOE_ASSEMBLE_UP && !MOE_PAIRS && !MOE_LATENT_PUSH);
#else
constexpr uint32_t latent_ring = 65536 / (3 * MOE_GROUP * 64);
#endif
#ifdef NEMO_MOE_LARGE
#ifdef NEMO_WIDE_PLAN
static_assert(rows == 8192 && MOE_LANES == 3 && MOE_GROUP == 32 && !MOE_PAIRS && !MOE_READ_MODE);
#ifdef NEMO_DRAM_REORDER
static_assert(k == 32 && (NEMO_DRAM_REORDER == 2 || NEMO_DRAM_REORDER == 3));
#else
static_assert(k == 24);
#endif
#elif defined(NEMO_MEDIUM_PLAN)
static_assert(rows == prompt_rows::local && capacity == prompt_rows::groups && MOE_LANES == 3 && MOE_GROUP == 32);
static_assert(NEMO_LANE_PLAN == 3 && NEMO_PREFER_LANE == 4 && NEMO_LANE_REUSE == 96 && NEMO_TILIZE_LATENT);
#else
static_assert(rows > 2048 && rows <= 4096);
#endif
#else
static_assert(65536 + rows * 64 <= 196608);
#endif
#else
constexpr uint32_t ring = 2 * lead, readers = MOE_LANES, latent_ring = ring;
#endif
static_assert(lead < ring && lead < latent_ring);
constexpr uint32_t bytes = MOE_GROUP * 64;
#if defined(NEMO_MOE_LARGE) || defined(NEMO_SHORT_LIST)
constexpr uint32_t stride = 34;
#else
constexpr uint32_t stride = (MOE_GROUP + 17) / 16 * 16;
#endif
constexpr uint32_t row_offset(uint32_t i) { return i / 16 * 1024 + (i % 16) * 32; }
auto count(uint32_t bank) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + bank * 16); }
uint64_t remote(uint32_t xy, uint32_t offset) { return get_noc_addr(xy >> 16, xy & 65535, offset); }

#ifdef NEMO_PEER_FANOUT
#include "peer_fanout.hpp"
#endif
#ifdef NEMO_PRODUCT_DMA
#include "product_dma.hpp"
#endif
#include "partition_probe.hpp"
#include "assignment.hpp"
#ifdef NEMO_LANE_REUSE
#include "lane_reuse.hpp"
#endif
#ifdef NEMO_GROUP_CAST
#include "group_cast.hpp"
#endif
#ifdef NEMO_PUSH_W1
#include "direct_w1.hpp"
#endif
#ifdef NEMO_GROUP_BATCH
#include "group_batch.hpp"
static_assert(NEMO_TILIZE_LATENT && NEMO_LANE_REUSE && ring == 24 && latent_ring == 32);
#endif
#ifdef NEMO_PEER_READS
#include "peer_reads.hpp"
static_assert(NEMO_TILIZE_LATENT && lane_reuse::slots == prompt_rows::slots && tile_bytes == 196608);
#endif
#ifdef NEMO_LANE_TILER
#include "lane_tiler.hpp"
static_assert(NEMO_PEER_READS == 2 && NEMO_LANE_REUSE == 96 && ring == 24 && latent_ring == 32);
static_assert(rows == 4096 && projection::tilers + 56 == 131 && NEMO_LANE_TILER <= ring);
#endif
#ifdef NEMO_READER_STORE
#include "reader_store.hpp"
#endif
#if NEMO_ROW_GATHER == 4
#include "local_column.hpp"
#endif
void kernel_main() {
    events::stamp(0);
#ifdef MOE_PAYLOAD
#ifdef NEMO_GATE_READERS
    if (get_arg_val<uint32_t>(0) % 4 < NEMO_GATE_READERS) {
        route_rows<17>();
    } else
#endif
    {
        projection::run();
    }
#endif
    events::stamp(1);
#if NEMO_SHORT_ROUTE >= 3
    // On ordinary workers the projection has retired CB26 and CB3.
    // Split gates project on the reader itself, which cannot start
    // the prefix until its own projection has returned.
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
#endif
    const uint32_t slot = get_arg_val<uint32_t>(0);
    const uint32_t bank = slot / readers, lane = slot % readers, planner = get_arg_val<uint32_t>(1);
    const uint32_t list = get_write_ptr(20), tiles = get_write_ptr(16);
    constexpr auto a = TensorAccessorArgs<5>();
#ifndef NEMO_HOLD_LATENT
    const auto latent = TensorAccessor(a, get_arg_val<uint32_t>(2), 1536);
#endif
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(3), 2048);
#ifdef NEMO_PRODUCT_DMA
    static_assert(k == 32 && rows == 4096 && MOE_PACK_ROWS && NEMO_TILIZE_LATENT && NEMO_DRAM_REORDER == 3);
    static_assert(a.is_dram && !a.is_sharded && NUM_DRAM_BANKS == 8);
#if NEMO_PRODUCT_DMA & 1
    const product_dma::Stripe<2048> products(out, bank);
#endif
#if NEMO_PRODUCT_DMA & 2
    const product_dma::Stripe<1536> latents(latent, bank);
#endif
#endif
    for (uint32_t i = 0; i < (MOE_ASSEMBLE_UP ? 16 : sum_panels::counters); ++i) {
        noc_semaphore_set(count(i), 0);
    }
#ifdef NEMO_OVERLAP_SUM
    // The tiler's final shortcut panel has arrived. Reuse these four
    // counters for W2 arrivals before releasing the planner barrier.
    if (lane == 3) {
        for (uint32_t i = 8; i < 12; ++i) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), 0);
        }
    }
#endif
#ifdef NEMO_FEED
    // Lane two previously used these counters for the shortcut. Its
    // final read has completed before any planner acknowledgement.
    if constexpr (k == 24) {
        if (lane < 3) {
            for (uint32_t j = 0; j < 4; ++j) {
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + j)), 0);
            }
        }
    }
    auto feeder = [&](uint32_t part, uint32_t sem, uint32_t value) {
        const auto xy = get_arg_val<uint32_t>(projection::tilers + 56 + part * 3 + lane);
        noc_semaphore_inc(remote(xy, get_semaphore(sem)), value);
    };
#endif
#ifdef NEMO_PUSH_W1
    if constexpr (k == 24) {
        if (lane < 3) {
            direct_w1::reset();
        }
    }
#endif
#ifdef NEMO_GROUP_CAST
    if constexpr (k == 24) {
        noc_semaphore_set(group_cast::ready(), 0);
    }
#endif
    noc_semaphore_inc(remote(planner, get_semaphore(5)), 1);
    noc_async_atomic_barrier();
#if NEMO_SHORT_ROUTE >= 2
    // With direct scores the two selectors have private CB22 regions.
    // Otherwise the second selector can borrow CB0 before it receives
    // any expert inputs. Neither selector advances the CB pointers.
    static_assert(rows == 128 && NEMO_SHORT_LIST == 2 && lead == 8 && ring > lead);
    static_assert(65536 + rows * 64 <= tile_bytes && 2 * k * bytes >= 4224);
#ifdef NEMO_SCORE_L1
    const auto index = get_arg_val<uint32_t>(17);
    short_routes::select<1, 5, 19>(index, planner, route_slice::score_base(56 + index));
#else
    short_routes::select<1, 5, 19>(get_arg_val<uint32_t>(17), planner, get_write_ptr(0));
#endif
#endif
#ifdef NEMO_HOLD_LATENT
    // The projection wrote four 2048 B pages of 32 consecutive
    // BF16 rows. CB28 has exactly four pages and no later producer.
    // The planner barrier covers the readers of all 24 columns.
    static_assert(k == 32 && readers == 3 && rows == 128 && MOE_GROUP == 32);
    static_assert(NEMO_SHORT_FACES == 2 && NEMO_SHORT_ROUTE == 5 && NEMO_FAST_PROMPT_PROJECTION);
    static_assert(latent_ring == lead + 2 && ring == 12 && lead == 8);
#elif defined(NEMO_SHORT_FACES)
    // This worker just drained the final stores to its own 64-byte
    // column. Its projection no longer uses CB27, alias of CB16.
    // Fill the immutable tail of CB16 while the planner is still busy.
    static_assert(NEMO_SHORT_FACES == 1 || NEMO_SHORT_FACES == 2);
    static_assert(k == 32 && rows == 128 && readers == 3 && NEMO_SHORT_LIST == 2);
    static_assert(latent_ring == 10 && lead == 8 && MOE_GROUP == 32 && 65536 + rows * 64 <= tile_bytes);
    static_assert(!MOE_PAIRS && !MOE_ASSEMBLE_UP && !MOE_LATENT_PUSH && !MOE_READ_MODE);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read_one_packet(latent.get_noc_addr(r) + slot * 64, tiles + 65536 + 64 * r, 64);
    }
    noc_async_read_barrier();
#elif defined(NEMO_EARLY_COLUMN)
    // Projection Y has 24 independent 64-byte writers, one per W2
    // worker. Our own stores have drained. CB27 (alias of CB16) and
    // CB25/28 (aliases of CB23) are retired on this worker. The route
    // builder on the other RISC still owns CB22, which we do not use.
    static_assert(k == 32 && readers == 3 && !MOE_ASSEMBLE_UP && rows == 4096);
    static_assert(MOE_GROUP == 32 && MOE_LANES == 3 && tile_bytes >= 196608);
    for (uint32_t part = 0; part < 2; ++part) {
        uint32_t base = part ? get_write_ptr(23) : tiles + 65536;
        for (uint32_t r = 0; r < 2048; ++r) {
            noc_async_read_one_packet(latent.get_noc_addr(2048 * part + r) + slot * 64, base + r * 64, 64);
        }
    }
    noc_async_read_barrier();
#endif
#if NEMO_SHORT_LIST == 2
    auto release = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait_min(release, 1);
#else
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
#endif
    events::stamp(2);
#ifdef NEMO_GROUP_CAST
    // All paired projection inputs have retired before this release.
    if constexpr (k == 24) {
        if (!bank && lane < MOE_LANES) {
            group_cast::advertise(list);
        }
    }
#endif
#ifdef NEMO_LANE_TILER
    // Every projection and every CB24 counter reset precedes the
    // planner release. W2 bank zero sends its lane tiler the shared
    // CB20, CB16 and CB24 bases exactly once, even for an empty list.
    if constexpr (k == 32) {
        if (!bank) {
            const auto xy = get_arg_val<uint32_t>(projection::tilers + 56);
            noc_semaphore_inc(remote(xy, get_semaphore(lane_tiler::records)), list);
            noc_semaphore_inc(remote(xy, get_semaphore(lane_tiler::tiles)), tiles);
            noc_semaphore_inc(remote(xy, get_semaphore(lane_tiler::counter)), get_write_ptr(24));
            noc_async_atomic_barrier();
        }
    }
#endif
    if (lane == MOE_LANES) {
#ifdef NEMO_OVERLAP_SUM
        auto selected = TensorAccessor(a, get_arg_val<uint32_t>(15), 128);
        auto partial = TensorAccessor(a, get_arg_val<uint32_t>(16), 8192);
#ifdef NEMO_SUM_READER
        static_assert(k == 24 && rows == 4096 && NEMO_MOE_HALF_PULL && sum_panels::rows == 128);
        static_assert(a.is_dram && !a.is_sharded && NUM_DRAM_BANKS == 8);
#elif defined(NEMO_SUM_AHEAD)
        weighted::zero_pad(weighted::ahead ? 20 : 10);
#else
        weighted::zero_pad();
#endif
        events::stamp(3);
        constexpr uint32_t width = sum_panels::rows;
        for (uint32_t base = 0; base < rows; base += width) {
            const uint32_t p = base / width, shift = 8 * (3 - p % 4);
#ifdef NEMO_SUM_READER
            // Selection is immutable at planner release. Rows bank,
            // bank+8, ... occupy 16 consecutive 128-byte pages on this
            // DRAM bank. The previous panel has drained its mailbox.
            noc_async_read_one_packet(selected.get_noc_addr(base + bank), get_write_ptr(21), 2048);
#endif
#if defined(NEMO_HALF_SUM) || defined(NEMO_MOE_LARGE)
            // CB24 is shared at identical offsets. These lane-3
            // counters are idle after the shortcut projection.
            auto flag = count(p / 4);
#else
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
#endif
#ifdef NEMO_FOURTH_START
            constexpr uint32_t contributors = 32;
#else
            constexpr uint32_t contributors = 24;
#endif
            noc_semaphore_wait_min(flag, contributors * (0x01010101u & (~0u << shift)));
#ifdef NEMO_SUM_READER
            noc_async_read_barrier();
#endif
#ifdef NEMO_SUM_AHEAD
            weighted::panel(
                base + bank, base + width < rows ? base + width : rows, selected, out, partial, get_write_ptr(21));
#else
            for (uint32_t row = base + bank; row < base + width && row < rows; row += 8) {
#ifdef NEMO_SUM_READER
                weighted::finish_row(row, partial, get_write_ptr(21));
#else
                weighted::row(row, selected, out, partial, get_write_ptr(21));
#endif
#ifdef NEMO_MOE_HALF_PULL
                // The usual 128-row scatter watermark still guards the whole
                // panel. Signal the first 64 rows after all eight local writes
                // have drained. The final signal stays on the original words.
                static_assert(width == 128 && rows == 4096 && projection::links == 2);
                if (row == base + bank + 56) {
                    projection::signal(projection::fabric, 2, 8 + sum_panels::credit(p), 1u << (4 * (7 - p % 8)));
                }
#endif
            }
#endif
            events::stamp(sum_panels::stamp(p));
#if defined(NEMO_HALF_SUM) || defined(NEMO_MOE_LARGE)
            // Eight arrivals fit in a nibble. Pack eight panels per semaphore.
            projection::signal(projection::fabric, projection::links, sum_panels::credit(p), 1u << (4 * (7 - p % 8)));
#else
            projection::signal(projection::fabric, projection::links, p / 4, 2u << shift);
#endif
            if (p == 0) {
                events::stamp(4);
            }
        }
        events::stamp(5);
        if (bank == 0) {
            events::flush(5);
        }
#endif
        return;
    }
#ifdef NEMO_SLOT_REUSE
    static_assert(MOE_BALANCE == NEMO_SLOT_BALANCE && capacity == slot_order::capacity);
    constexpr uint32_t map_bytes = 2 * capacity;
#else
    constexpr uint32_t map_bytes = 0;
#endif
    constexpr uint32_t list_bytes = (map_bytes + 2 * stride * (capacity + 1) + sum_panels::extra + 31) / 32 * 32;
#ifdef NEMO_LANE_PLAN
    static_assert(capacity == lane_plan::capacity && stride == lane_plan::stride && MOE_BALANCE == 0 && !MOE_PAIRS);
    static_assert(list_bytes <= 2 * lane_plan::lanes * lane_plan::words);
    const auto bytes_per_lane = 2 * lane_plan::words;
#if NEMO_SHORT_LIST == 2
    static_assert(rows == 128 && NEMO_LANE_PLAN == 3 && MOE_LANES == 3 && MOE_GROUP == 32);
    const auto needed = lane_plan::bytes_for(assignment::size(lane, *release - 1));
    noc_async_read(remote(planner, list + lane * bytes_per_lane), list, needed);
#else
    noc_async_read(remote(planner, list + lane * bytes_per_lane), list, bytes_per_lane);
#endif
#else
    noc_async_read(remote(planner, list), list, list_bytes);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    events::stamp(3);
    const auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list);
#if MOE_PAIRS
    const uint32_t stream = 3 * (bank % assignment::banks) + lane;
#else
    const uint32_t stream = lane;
#endif
    const uint32_t groups = assignment::size(stream, records[0]);
#ifdef NEMO_LANE_REUSE
    static_assert(NEMO_LANE_PLAN == 3 && rows == prompt_rows::local && sum_panels::rows == 128 && MOE_GROUP == 32);
    auto order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(31));
#ifndef NEMO_LANE_DRAIN
#define NEMO_LANE_DRAIN 0
#endif
    lane_reuse::plan<NEMO_LANE_REUSE, NEMO_LANE_DRAIN>(stream, groups, records, order);
#ifdef NEMO_PEER_READS
    peer_reads::init(tiles);
#endif
    // The weight RISC invalidates its cache after semaphore 2.
    asm volatile("fence" ::: "memory");
#endif
#ifdef NEMO_READER_STORE
    noc_semaphore_set(reader_store::signal(), 0);
#endif
#if NEMO_SHORT_ROUTE >= 3
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 2);
#else
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
#endif
#ifdef NEMO_DOT_ROWS
#ifdef NEMO_PANEL_DOT
    static_assert(rows == 4096 && NEMO_DOT_ROWS == 2 && NEMO_PEER_READS == 2);
    static_assert(NEMO_LANE_PLAN == 3 && MOE_GROUP == 32 && NEMO_LANE_REUSE == 96);
    auto mask_for = [&](uint32_t first) {
        uint32_t bits = 0;
        for (uint32_t j = 0; j < 16 && first + j < groups; ++j) {
            // Use the same permuted index as the weight and scatter paths.
            const auto n = records[order[first + j] + 1];
            bits |= uint32_t(n <= 16) << j;
        }
        return bits;
    };
    const auto initial = groups | (mask_for(0) << 16);
#else
    static_assert(rows == 128 && NEMO_SHORT_LIST == 2 && NEMO_LANE_PLAN == 3 && MOE_GROUP == 32);
    const auto initial = groups | (lane_plan::dot_mask(records, 0, groups) << 16);
#endif
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, NEMO_DOT_ROWS == 2 ? initial : groups);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, initial);
#else
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, groups);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, groups);
#endif
#ifdef NEMO_ACTIVE_ROWS
    static_assert(k == 24 && rows == 128 && NEMO_SHORT_LIST == 2 && NEMO_LANE_PLAN == 3);
    const auto packet = groups | (lane_plan::pack_mask(records, 0, groups) << 16);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, packet);
#else
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, groups);
#endif
#if defined(NEMO_LANE_TILER) || defined(NEMO_GROUP_CAST)
    constexpr uint32_t producer = 0;
#elif defined(NEMO_FEED)
    static_assert(!MOE_ASSEMBLE_UP && !MOE_PAIRS && !MOE_LATENT_PUSH && MOE_GROUP == 32);
    constexpr uint32_t producer = 0;
    if constexpr (k == 24) {
        if (!bank) {
            for (uint32_t j = 0; j < 4; ++j) {
                feeder(j, 0, get_write_ptr(0));
                feeder(j, 1, list);
            }
            noc_async_atomic_barrier();
        }
    }
#else
    constexpr uint32_t producer = MOE_ASSEMBLE_UP ? 24 : 32;
#endif
#if MOE_ASSEMBLE_UP
    // After every peer has published group g each has consumed g-lead.
    // A double-length ring permits the owner to assemble g+lead now.
    constexpr uint32_t slots_x = 2 * lead;
    const uint32_t x_base = k == 24 ? get_write_ptr(23) : 0;
    const uint32_t column = x_base + slots_x * 3 * bytes;
#else
    constexpr uint32_t slots_x = latent_ring;
    const uint32_t x_base = tiles;
#ifdef MOE_PAYLOAD
#ifdef NEMO_HOLD_LATENT
    // All W2 workers share the CB28 descriptor. Popping the fourth
    // packed projection page has returned its pointer to the base.
    const uint32_t column = get_read_ptr(28);
#else
    [[maybe_unused]] const uint32_t column = tiles + 65536;
#endif
#else
    const uint32_t column = k == 32 ? get_write_ptr(23) : 0;
#endif
#endif
#ifdef NEMO_SLOT_REUSE
    const auto order = slot_order::offsets<sum_panels::extra>(records);
    auto record = [&](uint32_t g) { return records + order[assignment::index(stream, g)]; };
#elif defined(NEMO_LANE_REUSE)
    auto record = [&](uint32_t g) { return records + order[g]; };
#elif defined(NEMO_LANE_PLAN)
    auto record = [&](uint32_t g) { return records + stride * (lane_plan::header + g); };
#else
    auto record = [&](uint32_t g) { return records + stride * (1 + assignment::index(stream, g)); };
#endif
#if !MOE_PAIRS
    constexpr bool deferred_ack = (MOE_ASYNC_NOTIFY & (k == 24 ? 1 : 2)) != 0;
    // Blackhole forces even nominally posted atomics to be nonposted.
    // Always drain the acknowledgements before the end of the program.
    static_assert(MOE_ASYNC_NOTIFY >= 0 && MOE_ASYNC_NOTIFY < 4);
    // A single producer increments each destination counter. Its data
    // is already visible (pack completion or read barrier). Counter N
    // implies N completed groups even if the increments arrive out of
    // order. Both sides consume all N increments before leaving.
    auto publish = [](uint32_t peers, uint32_t first, uint32_t id) {
#ifdef NEMO_PEER_FANOUT
        peer_fanout::increment<1>(peers, get_write_ptr(24) + 16 * (first + id), 1);
#else
        for (uint32_t c = 0; c < 8; ++c) {
            noc_semaphore_inc(remote(get_arg_val<uint32_t>(peers + c), get_write_ptr(24) + 16 * (first + id)), 1);
        }
#endif
        if constexpr (!deferred_ack) {
            noc_async_atomic_barrier();
        }
    };
#ifdef NEMO_GROUP_BATCH
    // CB16 on W1 and W2 keeps 24 or 32 groups. At most four releases
    // can be held here. Seed latents are handed out individually. A W2
    // gather through g only needs W1 through g+3 and thus latents through
    // g+4, already released by a previous batch or the eight-group seed.
    auto collect_batch = [&](uint32_t i) {
        constexpr uint32_t pages = k == 24 ? 4 : 3;
        const uint32_t n = k == 32 && i < lead ? 1 : group_batch::take(i, groups);
        for (uint32_t j = 0; j < n; ++j) {
            cb_wait_front(16, pages);
            cb_pop_front(16, pages);
        }
        return n;
    };
    auto publish_batch = [&](uint32_t n) {
        if (n == 1) {
            publish(4, 0, bank);
        } else if (n) {
            for (uint32_t c = 0; c < 8; ++c) {
                noc_semaphore_inc(remote(get_arg_val<uint32_t>(4 + c), get_write_ptr(24) + 16 * bank), n);
            }
            if constexpr (!deferred_ack) {
                noc_async_atomic_barrier();
            }
        }
    };
#endif
#if MOE_LATENT_PUSH
    // Both projections allocate CB0 immediately after their common
    // buffers. Capture the initial address before the W2 write pointer
    // starts rolling over its two slots. W1 allocates lead slots instead.
    const uint32_t activation_base = get_write_ptr(0);
#if MOE_LATENT_PUSH >= 2
    // Read physical endpoints independently of the W1 bank mapping.
    uint32_t low = get_arg_val<uint32_t>(4), high = low;
    if constexpr (k == 32) {
        for (uint32_t j = 1; j < 8; ++j) {
            const auto xy = get_arg_val<uint32_t>(4 + j);
            low = xy < low ? xy : low;
            high = xy > high ? xy : high;
        }
    }
#endif
    static_assert(lead <= 3 && !MOE_ASSEMBLE_UP && MOE_GROUP == 32);
#endif
#ifdef NEMO_TILIZE_LATENT
#ifdef NEMO_SHORT_LIST
    static_assert(rows == 128 && NEMO_SHORT_LIST == 2 && (k == 24 || k == 32));
#elif defined(NEMO_DRAM_REORDER)
    static_assert(k == 32 && NEMO_DRAM_REORDER == 3);
#else
    static_assert(k == 24);
#endif
    // Projection is over. CB25 uses four pages per transaction with
    // three live pages. Every DRAM packet begins on a 64-byte line.
#if NEMO_GATHER_WINDOW == 3
    // Four slots, eight independently fenced seed groups. Each later
    // pair uses a cumulative reservation, exactly as on CB0.
    const auto raw = get_write_ptr(25);
#endif
    auto issue_latent = [&](uint32_t g) {
        auto entry = record(g);
        const uint32_t n = entry[1];
#if NEMO_GATHER_WINDOW == 3
        static_assert(k == 32 && lead == 8 && bytes == 2048);
        peer_reads::reserve_pair<25, 4>(g > lead ? g - lead : 0);
        const auto dst = raw + (g % 4) * 4 * bytes;
#else
        cb_reserve_back(25, 4);
        const uint32_t dst = get_write_ptr(25);
#endif
#if NEMO_PRODUCT_DMA & 2
        latents.fetch(entry, n, dst);
#else
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = entry[2 + i] / 10;
            noc_async_read_one_packet(latent.get_noc_addr(row) + 192 * bank, dst + 192 * i, 192);
        }
#endif
    };
#ifdef NEMO_GROUP_BATCH
    uint32_t submitted = 0;
    auto release_latent = [&]() { publish_batch(collect_batch(submitted++)); };
#else
    auto release_latent = [&]() {
        cb_wait_front(16, 3);
        cb_pop_front(16, 3);
        publish(4, 0, bank);
    };
#endif
    auto reorder = [&](uint32_t) {
        // A prior read barrier covers both input streams. W2 has
        // gathered every W1 result through g-lead before publishing g.
        // This also protects the old remote reads of the same CB16 slot.
        cb_push_back(25, 4);
        release_latent();
    };
#else
#ifdef MOE_PAYLOAD
    auto column_address = [&](uint32_t row) {
#ifdef NEMO_MOE_LARGE
        if constexpr (k == 32) {
            if (row >= 2048) {
                return get_write_ptr(23) + 64 * (row - 2048);
            }
        }
#endif
        return column + 64 * row;
    };
#endif
#ifdef NEMO_DRAM_REORDER
    static_assert(k == 32 && MOE_GROUP == 32 && !MOE_ASSEMBLE_UP && !MOE_PAIRS);
    // A 32-byte DRAM read into a tile face can disagree in address
    // bit 5. Stage complete 192-byte bank stripes in unused column
    // space before scattering their halves via the local NoC.
#ifdef NEMO_WIDE_PLAN
    constexpr uint32_t resident = 3488;
    static_assert((resident - 2048) * 64 + 32 * 192 == 98304);
    const uint32_t staging = column_address(resident);
#else
    static_assert(rows == 4096);
    const uint32_t staging = column_address((NEMO_DRAM_REORDER & 1) ? 0 : rows / 2);
#endif
    auto from_dram = [](uint32_t row) {
#ifdef NEMO_WIDE_PLAN
        return NEMO_DRAM_REORDER == 3 || row >= resident;
#else
        return NEMO_DRAM_REORDER & (row < rows / 2 ? 1 : 2);
#endif
    };
#endif
    auto reorder = [&](uint32_t g) {
        auto entry = record(g);
#ifdef NEMO_WIDE_PLAN
        const lane_plan::Destinations destinations(entry[1]);
        const uint32_t n = destinations.count;
#else
        const uint32_t n = (NEMO_TIMING_MASK & 16) && g >= ring ? 0 : entry[1];
#endif
#ifdef NEMO_ROW_GATHER
        static_assert(k == 32 && readers == 3 && MOE_GROUP == 32 && !MOE_ASSEMBLE_UP);
        const bool local = NEMO_ROW_GATHER == 2 || (NEMO_ROW_GATHER == 4 && g >= lead);
        const uint32_t dst_base = x_base + (g % slots_x) * 3 * bytes;
#if NEMO_ROW_GATHER == 3
        uint32_t source[32];
        for (uint32_t i = 0; i < n; ++i) {
            source[i] = column_address(entry[2 + i] / 10);
        }
#endif
        for (uint32_t j = 0; j < 3; ++j) {
            if (local && j == lane) {
                continue;
            }
            noc_async_read_one_packet_set_state(remote(get_arg_val<uint32_t>(12 + j), column), 32);
#pragma GCC unroll 4
            for (uint32_t i = 0; i < n; ++i) {
#if NEMO_ROW_GATHER == 3
                const uint32_t src = source[i];
#else
                const uint32_t src = column_address(entry[2 + i] / 10);
#endif
                const uint32_t dst = dst_base + j * bytes + row_offset(i);
                noc_async_read_one_packet_with_state<false>(src, dst);
                noc_async_read_one_packet_with_state<false>(src + 32, dst + 512);
            }
        }
        // Every remote row is exactly two 32-byte face reads. Account
        // for the entire group before the next barrier, including n=0.
        noc_async_read_inc_num_issued(n * (local ? 4 : 6));
#if NEMO_ROW_GATHER == 4
        if (local) {
            noc_semaphore_wait_min(local_column::signal(), g + 1);
        }
#else
        if constexpr (local) {
            // The caller's lane owns the matching immutable column.
            // Its two faces can be filled while remote reads are pending.
            for (uint32_t i = 0; i < n; ++i) {
                const auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(column_address(entry[2 + i] / 10));
                auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + lane * bytes + row_offset(i));
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 8; ++j) {
                    dst[j] = src[j];
                    dst[128 + j] = src[8 + j];
                }
            }
            asm volatile("fence" ::: "memory");
        }
#endif
#elif (MOE_READ_MODE & 1) && defined(MOE_PAYLOAD)
        // Every row for a column is on the same peer. Set the header
        // once for all face reads, then vary only the two L1 addresses.
        const uint32_t dst_base = x_base + (g % slots_x) * 3 * bytes;
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read_one_packet_set_state(remote(get_arg_val<uint32_t>(12 + j), column), 32);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t src = column_address(entry[2 + i] / 10);
                const uint32_t dst = dst_base + j * bytes + row_offset(i);
                noc_async_read_one_packet_with_state(src, dst);
                noc_async_read_one_packet_with_state(src + 32, dst + 512);
            }
        }
#else
#ifdef NEMO_DRAM_REORDER
        uint32_t pending = 0;
#endif
        for (uint32_t i = 0; i < n; ++i) {
#ifdef NEMO_WIDE_PLAN
            const uint32_t row = destinations.get(i, entry[2 + i]) / 10;
#else
            const uint32_t row = entry[2 + i] / 10;
#endif
            const uint32_t dst = x_base + (g % slots_x) * 3 * bytes + row_offset(i);
#ifdef NEMO_DRAM_REORDER
            if (from_dram(row)) {
                const auto src = latent.get_noc_addr(row) + 192 * bank;
                noc_async_read_one_packet(src, staging + i * 192, 192);
                pending |= 1u << i;
                continue;
            }
#endif
            for (uint32_t j = 0; j < 3; ++j) {
#ifdef MOE_PAYLOAD
                auto src = remote(get_arg_val<uint32_t>(12 + j), column_address(row));
#else
                auto src = get_noc_addr(column + 192 * row + 64 * j);
#endif
                noc_async_read_one_packet(src, dst + j * bytes, 32);
                noc_async_read_one_packet(src + 32, dst + j * bytes + 512, 32);
            }
        }
#ifdef NEMO_DRAM_REORDER
        if (pending) {
            noc_async_read_barrier();
            const auto source = get_noc_addr(staging);
            while (pending) {
                const auto i = __builtin_ctz(pending);
                pending &= pending - 1;
                const auto dst = x_base + (g % slots_x) * 3 * bytes + row_offset(i);
#pragma GCC unroll 3
                for (uint32_t j = 0; j < 3; ++j) {
                    const auto src = source + i * 192 + 64 * j;
                    noc_async_read_one_packet(src, dst + j * bytes, 32);
                    noc_async_read_one_packet(src + 32, dst + j * bytes + 512, 32);
                }
            }
        }
#endif
#endif
#if NEMO_SHORT_FACES == 2
        // The seed groups need their own barrier. Subsequent groups
        // share the barrier and publication point of the W1 gather.
        if (g >= lead) {
            return;
        }
#endif
        noc_async_read_barrier();
#if MOE_LATENT_PUSH
        // The first lead entries go into empty slots. After the priming
        // pass, g-lead has been gathered from all eight W1 workers, each
        // of which has therefore finished reading this same CB0 slot.
        constexpr uint32_t strip = 3 * bytes;
        const uint32_t from = x_base + g % slots_x * strip;
        const uint32_t to = activation_base + (g % lead * 8 + bank) * strip;
#if MOE_LATENT_PUSH == 1
        for (uint32_t j = 0; j < 8; ++j) {
            const auto xy = get_arg_val<uint32_t>(4 + (bank + j) % 8);
            noc_async_write_one_packet(from, remote(xy, to), strip);
        }
#else
        const auto first = noc_index == 0 ? low : high;
        const auto last = noc_index == 0 ? high : low;
        const auto target = get_noc_multicast_addr(first >> 16, first & 65535, last >> 16, last & 65535, to);
        noc_async_write_multicast(from, target, strip, 8);
#endif
        noc_async_write_barrier();
#endif
        publish(MOE_ASSEMBLE_UP ? 17 : 4, 0, bank);
    };
#endif
    if constexpr (k == producer) {
#if !defined(NEMO_EARLY_COLUMN) && !defined(NEMO_TILIZE_LATENT) && !defined(NEMO_SHORT_FACES)
        for (uint32_t r = 0; r < rows; ++r) {
#ifdef NEMO_DRAM_REORDER
            if (from_dram(r)) {
                continue;
            }
#endif
#ifdef MOE_PAYLOAD
            noc_async_read_one_packet(latent.get_noc_addr(r) + (3 * bank + lane) * 64, column_address(r), 64);
#else
            noc_async_read_one_packet(latent.get_noc_addr(r) + 192 * bank, column + r * 192, 192);
#endif
        }
        noc_async_read_barrier();
#endif
#ifdef MOE_PAYLOAD
#if NEMO_ROW_GATHER == 4
        noc_semaphore_set(local_column::signal(), 0);
#elif NEMO_ROW_GATHER == 2
        invalidate_l1_cache();
#endif
#ifdef NEMO_PUSH_W1
        // CB22 is retired by the planner barrier. Use the same atomic
        // fence as the startup arrivals below.
        if (groups) {
            cb_reserve_back(0, k);
            direct_w1::advertise(bank);
        }
#endif
        // Columns are immutable until every group finishes. The three
        // pipelines only synchronize here and in the routing preamble.
        for (uint32_t j = 0; j < 3; ++j) {
            noc_semaphore_inc(remote(get_arg_val<uint32_t>(12 + j), get_semaphore(3)), 1);
        }
        noc_async_atomic_barrier();
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 3);
#ifdef NEMO_FOURTH_START
        if (!lane) {
            const auto helper = get_arg_val<uint32_t>(projection::tilers + 56 + bank);
            noc_semaphore_inc(remote(helper, get_semaphore(4)), column_address(0));
            noc_semaphore_inc(remote(helper, get_semaphore(5)), column_address(2048));
            noc_async_atomic_barrier();
            noc_semaphore_inc(remote(helper, get_semaphore(6)), 1);
            noc_async_atomic_barrier();
        }
#endif
#endif
        for (uint32_t g = 0; g < lead && g < groups; ++g) {
#ifdef NEMO_TILIZE_LATENT
            issue_latent(g);
            noc_async_read_barrier();
#endif
            reorder(g);
        }
    }
#endif
#ifdef NEMO_STREAM_TAIL
    uint32_t panel = 0;
    constexpr uint32_t panels = (rows + sum_panels::rows - 1) / sum_panels::rows;
    auto ready = [&](uint32_t next) {
#ifdef NEMO_SHORT_EIGHT
        static_assert(panels == 16 && NEMO_SHORT_LIST == 2 && rows == 128);
        while (panel < panels && records[sum_panels::cutoff(panel)] <= next) {
#else
        while (panel < panels && records[sum_panels::mark(rows) + panel] <= next) {
#endif
#ifdef NEMO_OVERLAP_SUM
#if NEMO_PEER_FANOUT & 4
            static_assert(k == 32 && NEMO_MOE_LARGE && sum_panels::rows == 128);
            peer_fanout::increment<2>(
                projection::tilers + 1, get_write_ptr(24) + 16 * (panel / 4), 1u << (8 * (3 - panel % 4)));
#else
            for (uint32_t j = 0; j < 8; ++j) {
                uint32_t peer = get_arg_val<uint32_t>(projection::tilers + 2 * j + 1);
#if defined(NEMO_HALF_SUM) || defined(NEMO_MOE_LARGE)
                noc_semaphore_inc(remote(peer, get_write_ptr(24) + 16 * (panel / 4)), 1u << (8 * (3 - panel % 4)));
#else
                noc_semaphore_inc(remote(peer, get_semaphore(8 + panel / 4)), 1u << (8 * (3 - panel % 4)));
#endif
            }
#endif
            noc_async_atomic_barrier();
#else
            projection::signal(projection::workers, projection::helpers, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
#endif
            events::stamp(sum_panels::stamp(panel));
            ++panel;
        }
    };
#endif
    events::stamp(4);
#if MOE_PAIRS
    // Rotate over a local subset of DRAM banks, then reassemble a
    // full group in K order. Each owner receives its own channel for
    // producer ready and consumer credits on the opposite projection.
    constexpr auto banks = assignment::banks, owners = assignment::owners;
    constexpr auto slots = ring / banks;
    static_assert(MOE_GROUP == 32 && MOE_PACK_ROWS && ring % banks == 0);
    auto peer = [&](uint32_t c) { return get_arg_val<uint32_t>(4 + c * banks + bank % banks); };
    auto publish = [&]() {
        for (uint32_t c = 0; c < owners; ++c) {
            noc_semaphore_inc(remote(peer(c), get_write_ptr(24) + 16 * (bank / banks)), 1);
        }
        noc_async_atomic_barrier();
    };
    for (uint32_t g = 0; g < groups; ++g) {
        if (g == groups / 4) {
            events::stamp(5);
        }
        if (g == groups / 2) {
            events::stamp(6);
        }
        const auto entry = record(g);
        const uint32_t n = (NEMO_TIMING_MASK & (k == 24 ? 16 : 32)) && g >= 3 ? 0 : entry[1];
        cb_reserve_back(0, k);
        const auto dst = get_write_ptr(0);
        if constexpr (k == 24) {
            // A 32-byte read from DRAM into a 32-byte face row can
            // select the other half of the 64-byte line. Transfer whole
            // rows, then permute in L1 or tilize on the unpacker.
#if MOE_PAIRS >= 2
            const auto raw = dst;
#else
            const auto raw = get_write_ptr(17);
#endif
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read_one_packet(latent.get_noc_addr(entry[2 + i] / 10), raw + 1536 * i, 1536);
            }
            noc_async_read_barrier();
#if MOE_PAIRS == 1
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t src = get_noc_addr(raw + 1536 * i);
                for (uint32_t c = 0; c < 24; ++c) {
                    const uint32_t row = dst + c * 2048 + row_offset(i);
                    noc_async_read_one_packet(src + 64 * c, row, 32);
                    noc_async_read_one_packet(src + 64 * c + 32, row + 512, 32);
                }
            }
            noc_async_read_barrier();
#endif
            if (g >= slots) {
                for (uint32_t c = 0; c < owners; ++c) {
                    noc_semaphore_wait_min(count(c), g + 1 - slots);
                }
            }
            cb_push_back(0, k);
            cb_wait_front(16, 4 * banks);
            publish();
#if MOE_PAIRS <= 2
            noc_semaphore_wait_min(count(0), g + 1);
#endif
            cb_pop_front(16, 4 * banks);
        } else {
            for (uint32_t j = 0; j < owners; ++j) {
                const uint32_t c = (bank / banks + j) % owners;
                noc_semaphore_wait_min(count(c), g + 1);
                const auto src = remote(peer(c), tiles + (g % slots) * banks * 8192);
                if (!(NEMO_TIMING_MASK & 2) || g < 3) {
                    for (uint32_t b = 0; b < banks; ++b) {
                        const uint32_t target = c * banks + (bank + b) % banks;
                        noc_async_read_one_packet(src + b * 8192, dst + target * 8192, 8192);
                    }
                }
            }
            noc_async_read_barrier();
            publish();
            cb_push_back(0, k);
            for (uint32_t b = 0; b < banks; ++b) {
                cb_wait_front(17, 3);
                const auto src = get_read_ptr(17);
                for (uint32_t i = 0; i < n; ++i) {
                    auto addr = out.get_noc_addr(entry[2 + i]) + 192 * assignment::source(bank, b);
                    noc_async_write_one_packet(src + i * 192, addr, 192);
                }
                noc_async_write_barrier();
                cb_pop_front(17, 3);
            }
#ifdef NEMO_STREAM_TAIL
            ready(assignment::index(stream, g + 1));
#endif
        }
    }
    if constexpr (k == 24) {
        for (uint32_t c = 0; c < owners; ++c) {
            noc_semaphore_wait_min(count(c), groups);
        }
    }
    noc_async_atomic_barrier();
#else
    // With a one-group lag, gather the next input while math consumes
    // this one. Two early latents suffice to start W1. Each arrival of
    // W2 input then releases the next latent before draining prior W2.
    // With multiple gathers in flight CB0 backpressure is local. W1
    // launches before awaiting W2, which seeds the first lead entries.
#ifdef NEMO_LANE_PLAN
    static_assert(!MOE_W1_LAG && !MOE_STAGES && !MOE_DEFER_SCATTER);
#ifdef NEMO_PUSH_LAG
    // UNPACK returns g before PACK publishes g. Gather g+2 into the
    // same CB0 slot before draining g from the 24-slot CB16 ring.
    static_assert(k == 24 && rows == 4096 && NEMO_TILIZE_LATENT && NEMO_LANE_PLAN == 3 && NEMO_PUSH_LAG == 2);
    constexpr uint32_t lag = NEMO_PUSH_LAG;
#else
    constexpr uint32_t lag = NEMO_LANE_PLAN >= (k == 24 ? 3 : 2) ? 1 : 0;
#endif
#else
    constexpr uint32_t lag = k == 24 && MOE_W1_LAG ? MOE_W1_LAG : ((MOE_STAGES & (k == 24 ? 1 : 2)) ? 1 : 0);
#endif
    static_assert(lag < lead);
    static_assert(lead >= 2);
    constexpr bool pending_store = MOE_DEFER_SCATTER && k == 32;
    static_assert(!pending_store || !lag);
#ifdef NEMO_OVERLAP_SCATTER
#ifdef NEMO_SHORT_LIST
    static_assert(k == 32 && lag == 1 && lead == 8 && rows == 128 && NEMO_LANE_PLAN == 3);
    static_assert(NEMO_SHORT_LIST == 2 && NEMO_TILIZE_LATENT && NEMO_QUARTER_SUM == 3);
#else
    static_assert(k == 32 && lag == 1 && lead == 8 && rows == 4096 && NEMO_LANE_PLAN == 3);
#endif
    static_assert(NEMO_OVERLAP_SCATTER == 1 || NEMO_OVERLAP_SCATTER == 2);
#endif
    auto retire = [&](uint32_t g) {
        noc_async_write_barrier();
        cb_pop_front(17, 3);
#ifdef NEMO_STREAM_TAIL
        // No group this lane will still scatter is below this ID.
        ready(assignment::index(stream, g + 1));
#endif
    };
#ifdef NEMO_PUSH_DEFER
    static_assert(k == 24 && NEMO_PUSH_W1 && lag <= 2);
    auto finish_push = [&]() {
        noc_async_write_barrier();
        publish(4, 0, bank);
        cb_pop_front(16, 4);
    };
#endif
#ifdef NEMO_GROUP_CAST
    group_cast::stream(bank, groups, record, out, publish, retire);
#else
    events::Stalls stalls;
    stalls.start();
#ifdef NEMO_PEER_READS
    static_assert(lag == 1 && !pending_store);
    const uint32_t own = get_arg_val<uint32_t>(35);
    const bool split = get_arg_val<uint32_t>(34) > 1;
#ifdef NEMO_PEER_LOW
    static_assert(rows == 4096 && projection::tilers + 56 == 131 && lag == 1);
    const bool writer_low = peer_reads::writer_low(bank, lane);
    auto issue_low = [&](uint32_t g) {
        // UNPACK pops low before CB0. A two-slot CB0 reservation for g
        // therefore guarantees the matching CB2 credit. Submit before
        // draining g-2 so DRAM can overlap publication or scatter.
        if (writer_low) {
            cb_reserve_back(2, 96);
            const uint32_t id = record(g)[0];
            if (g < 2 || id != record(g - 2)[0]) {
                const auto chunk = get_arg_val<uint32_t>(131 + id / 64);
                const auto src = get_noc_addr_from_bank_id<true>(bank, chunk) + (id % 64) * 96 * 896;
                plane_dma::issue<2>(src);
            }
        }
    };
#endif
#ifdef NEMO_SCATTER_AHEAD
    static_assert(k == 32 && lag == 1 && lead == 8 && MOE_PACK_ROWS && NEMO_PEER_READS == 2);
    static_assert(NEMO_SCATTER_AHEAD == 1 || NEMO_SCATTER_AHEAD == 2);
    // The previous result needs only its own W1 input, weights and
    // latent tilization, all already submitted. Hold CB17 until retire()
    // after the current gather. The final iteration has no next input.
    auto send_previous = [&](uint32_t t) {
        if (!t) {
            return;
        }
        cb_wait_front(17, 3);
        stalls.charge(4);
        const auto entry = record(t - 1);
        const uint32_t n = entry[1];
        const uint32_t src = get_read_ptr(17);
        for (uint32_t i = 0; i < n; ++i) {
            auto addr = out.get_noc_addr(entry[2 + i]) + 192 * bank;
            noc_async_write_one_packet(src + 192 * i, addr, 192);
        }
        stalls.charge(5);
    };
#endif
#ifdef NEMO_GATHER_WINDOW
    // Projection has retired CB4. Its alias CB0 starts on a physical
    // boundary and holds four W1 or three W2 groups. Reserve g+1
    // before waiting on g, so each mover can progress independently.
    // The latest required UNPACK for g+1 is g-2, already submitted.
    static_assert(rows == 4096 && NEMO_PAIR_COLUMNS && NEMO_TILIZE_LATENT && lead == 8);
    const auto inputs = get_write_ptr(0);
    auto begin_gather = [&](uint32_t g) {
        peer_reads::reserve_pair<0, k>(g);
        noc_semaphore_set(peer_reads::request(), (g + 1) * peer_reads::unit + inputs);
        noc_async_read_set_trid(peer_reads::tag(g));
#if NEMO_GATHER_WINDOW == 3
        if (g + lead < groups) {
            issue_latent(g + lead);
        }
#endif
        peer_reads::issue<false>(own, g, tiles, inputs + peer_reads::input_offset(g));
    };
    if (groups) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        begin_gather(0);
    }
#else
    if (groups) {
        peer_reads::reserve(0);
#ifdef NEMO_PEER_LOW
        issue_low(0);
#endif
    }
#endif
#endif
#ifdef NEMO_EARLY_GATHER
    static_assert(lag == 1 && lead == 8 && rows == 4096 && NEMO_PEER_READS == 2);
    constexpr uint32_t point = NEMO_EARLY_GATHER & 3;
    constexpr bool early_latent = NEMO_EARLY_GATHER & 4;
    static_assert(point <= 2 && (!early_latent || k == 32));
    uint32_t pending = own;
    auto gather_next = [&](uint32_t next) {
        if (next >= groups) {
            return;
        }
        // CB0[next] was reserved before the preceding output drain.
        // CB25[next+8] follows the completed push of CB25[next+7].
        // Their shared read barrier remains in the next iteration.
#if NEMO_EARLY_GATHER & 4
        if (next + lead < groups) {
            issue_latent(next + lead);
        }
#endif
        if constexpr (point) {
            pending = peer_reads::begin(own, next, tiles, get_write_ptr(0));
            if constexpr (k == 24 && point == 2) {
                // Once PACK is ready, leave outstanding sources for
                // the ordinary waits after publication. Cap polling.
                for (uint32_t i = 1; i < 4 && pending > 1 && !cb_pages_available_at_front(16, 4); ++i) {
                    pending = peer_reads::begin(pending, next, tiles, get_write_ptr(0));
                }
            }
        }
    };
#endif
#ifdef NEMO_HANDOFF_BANKS
    static_assert(lag == 1 && NEMO_SHORT_ROUTE == 5 && NEMO_SHORT_LIST == 2 && rows == 128);
    static_assert(2 <= NEMO_HANDOFF_AHEAD && NEMO_HANDOFF_AHEAD <= 4);
    const bool handoff = (NEMO_HANDOFF_BANKS >> bank) & 1;
#endif
    for (uint32_t t = 0; t < groups + lag; ++t) {
        if (t < groups) {
            const auto g = t;
#ifdef NEMO_DOT_ROWS
            // The previous packet must have been consumed before the
            // first output of the preceding 16 could be retired.
            static_assert(lag == 1);
            if (g && g % 16 == 0) {
#ifdef NEMO_PANEL_DOT
                const auto mask = mask_for(g);
#else
                const auto mask = lane_plan::dot_mask(records, g, groups);
#endif
                if constexpr (NEMO_DOT_ROWS == 2) {
                    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, mask);
                }
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, mask);
            }
#endif
#ifdef NEMO_ACTIVE_ROWS
            // A result from this octet cannot be required to send its
            // mask. Lag one has already retired the first of the previous
            // eight, so PACK consumed that packet even on a slow core.
            static_assert(lag == 1);
            if (g && g % 8 == 0) {
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, lane_plan::pack_mask(records, g, groups));
            }
#endif
            if (g == groups / 4) {
                events::stamp(5);
            }
            if (g == groups / 2) {
                events::stamp(6);
            }
#ifdef NEMO_PUSH_W1
            if constexpr (k == 24) {
                cb_reserve_back(0, k);
            }
#elif !defined(NEMO_PEER_READS)
            cb_reserve_back(0, k);
#endif
            stalls.charge(0);
#if (defined(NEMO_TILIZE_LATENT) || NEMO_SHORT_FACES == 2) && NEMO_GATHER_WINDOW != 3
            if constexpr (k == producer) {
                if (g + lead < groups) {
                    // Immutable rows can be prefetched before waiting
                    // for W1. Publication stays after the common fence.
#if NEMO_SHORT_FACES == 2
                    reorder(g + lead);
#else
#if NEMO_EARLY_GATHER & 4
                    // The first two gathers precede the first scatter.
                    if (g < 2) {
                        issue_latent(g + lead);
                    }
#else
                    issue_latent(g + lead);
#endif
#endif
                }
            }
#endif
#ifdef NEMO_PEER_READS
#if NEMO_SCATTER_AHEAD == 2
            stalls.charge(1);
            send_previous(t);
#endif
#ifdef NEMO_GATHER_WINDOW
            // The extra gather needs producer g+1. W1 publishes it
            // after gathering through g+3. Those latents were seeded
            // or published after W2 input g-5, well before this read.
            if (g + 1 < groups) {
                begin_gather(g + 1);
            }
#elif defined(NEMO_EARLY_GATHER)
            peer_reads::issue<false>(pending, g, tiles, get_write_ptr(0));
#else
            peer_reads::issue<false>(own, g, tiles, get_write_ptr(0));
#endif
#else
#ifdef NEMO_FEED
            if constexpr (k == 24) {
                for (uint32_t j = 0; j < 4; ++j) {
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + j)), g + 1);
                }
                if (g >= ring) {
                    for (uint32_t j = 0; j < 8; ++j) {
                        noc_semaphore_wait_min(count(j), g + 1 - ring);
                    }
                }
            } else
#endif
            {
                constexpr uint32_t cols = k / 8;
                uint32_t dst = get_write_ptr(0);
                uint32_t base = (k == 24 ? x_base : tiles) + (g % (k == 24 ? slots_x : ring)) * cols * bytes;
                constexpr uint32_t peers = MOE_ASSEMBLE_UP && k == 24 ? 17 : 4;
#ifdef NEMO_SPARSE_PEERS
                static_assert(rows == 128 && NEMO_SHORT_LIST == 2 && bytes == 2048 && peers == 4);
#ifdef NEMO_LIVE_FACES
                const auto active = record(g)[1];
                static_assert(NEMO_LIVE_FACES == 4 || NEMO_LIVE_FACES == 8 || NEMO_LIVE_FACES == 16);
                const bool top = active <= 16;
#else
                const bool top = record(g)[1] <= 16;
#endif
#endif
                for (uint32_t j = 0; j < 8; ++j) {
                    uint32_t c = (j + bank) % 8;
                    // Standalone probe. Once the first two W2 inputs have
                    // been consumed, W1 slot reuse is safe. W2 can only
                    // release the first lead+2 groups before that point.
#if NEMO_TIMING_MASK & 2048
                    static_assert((NEMO_TIMING_MASK & 2) && !MOE_ASSEMBLE_UP && !MOE_PAIRS);
                    if (g < (k == 24 ? lead + 2 : 2))
#endif
                    {
                        noc_semaphore_wait_min(count(c), g + 1);
                    }
#ifdef NEMO_PUSH_W1
                    if constexpr (k == 32) {
                        // This bank's W1 writes have already drained.
                        continue;
                    }
#endif
                    if (!(MOE_LATENT_PUSH && k == 24) && (!(NEMO_TIMING_MASK & (2 | (k == 24 ? 64 : 128))) || g < 2)) {
#ifdef NEMO_SPARSE_PEERS
                        // Only the first two faces contain live rows. Keep
                        // every tile in its usual position and retain the
                        // same physical strides regardless of MATH mode.
                        if (top) {
                            const auto src = remote(get_arg_val<uint32_t>(peers + c), base);
#pragma GCC unroll 4
                            for (uint32_t i = 0; i < cols; ++i) {
#ifdef NEMO_LIVE_FACES
                                // Active rows occupy the same prefix of both
                                // 16-column faces. Keep destination strides.
                                const auto from = src + i * bytes;
                                const auto to = dst + (c * cols + i) * bytes;
                                if (NEMO_LIVE_FACES < 16 && active <= NEMO_LIVE_FACES) {
                                    noc_async_read_one_packet(from, to, active * 32);
                                    noc_async_read_one_packet(from + 512, to + 512, active * 32);
                                } else {
                                    noc_async_read_one_packet(from, to, 512 + active * 32);
                                }
#else
                                noc_async_read_one_packet(src + i * bytes, dst + (c * cols + i) * bytes, 1024);
#endif
                            }
                            continue;
                        }
#endif
                        noc_async_read(
                            remote(get_arg_val<uint32_t>(peers + c), base), dst + c * cols * bytes, cols * bytes);
                    }
                }
            }
#endif
            stalls.charge(1);
#if NEMO_SCATTER_AHEAD == 1
            send_previous(t);
#endif
#ifdef NEMO_GATHER_WINDOW
            // A tag is reused only two iterations later. The current
            // group is still protected by the reader acknowledgment.
            noc_async_read_barrier_with_trid(peer_reads::tag(g));
            if (g + 1 == groups) {
                noc_async_read_set_trid(0);
                noc_async_read_barrier();
            }
#else
            noc_async_read_barrier();
#endif
#ifdef NEMO_HANDOFF_BANKS
            // The gather barrier also drains the previous operand. Its
            // group is still at least one ahead, including at the last push.
            const uint32_t future = g + NEMO_HANDOFF_AHEAD;
            if (handoff && future > 5 && future <= groups) {
                cb_push_back(NEMO_HANDOFF_CB, 96);
            }
#endif
#ifdef NEMO_PEER_READS
#ifdef NEMO_PEER_LOW
            // The local activation fence above also drained CB2. No
            // peer reads target the low plane, even on a reuse hit.
            if (writer_low) {
                cb_push_back(2, 96);
            }
#endif
            if (split) {
                noc_semaphore_wait_min(peer_reads::complete(), g + 1);
            }
#endif
#if MOE_ASSEMBLE_UP
            // Each gather frees one slot in the W1 output ring. Keep
            // this channel separate from the W1-to-W1 row readiness.
            if constexpr (k == 24) {
                if (g >= ring) {
                    for (uint32_t c = 0; c < 8; ++c) {
                        noc_semaphore_wait_min(count(8 + c), g + 1 - ring);
                    }
                }
            }
#endif
            cb_push_back(0, k);
#ifdef NEMO_LANE_TILER
            if constexpr (k == 32) {
                // Both the local and tagged peer reads have drained.
                if (lane_tiler::release<NEMO_LANE_TILER>(g + 1, groups)) {
                    const auto xy = get_arg_val<uint32_t>(projection::tilers + 56);
                    noc_semaphore_inc(remote(xy, get_semaphore(lane_tiler::credits + bank)), 1);
                    noc_async_atomic_barrier();
                }
            }
#endif
            if constexpr (pending_store) {
                // Each GEMM releases CB0 before reserving CB17. Keep
                // the prior result live during the next input gather.
                if (g) {
                    retire(g - 1);
                }
            }
#ifdef NEMO_FEED
            if constexpr (k == 32) {
                publish(4, 0, bank);
            }
#endif
#if MOE_ASSEMBLE_UP
            if constexpr (k == 32) {
                publish(4, 8, bank);
            }
#endif
            stalls.charge(2);
#if defined(NEMO_PEER_READS) && !defined(NEMO_GATHER_WINDOW)
            // Reserve early, before draining g-1, to start the next
            // reader as soon as its weight operands have space. CB0
            // has two slots. Releasing g-1 precedes its pack and needs
            // at most latent g+7, already submitted last iteration.
            if (g + 1 < groups) {
                peer_reads::reserve(g + 1);
#ifdef NEMO_PEER_LOW
                issue_low(g + 1);
#endif
                stalls.charge(0);
            }
#endif
#ifdef NEMO_PUSH_W1
            if constexpr (k == 32) {
                // Reserve before the next credit, including the tail
                // where no more tilized latents will be published.
                direct_w1::reserve_next(g, groups);
                stalls.charge(0);
                if (direct_w1::tail_credit(g, groups)) {
                    publish(4, 0, bank);
                }
            }
#endif
            if constexpr (k == producer) {
                if (g + lead < groups) {
#if NEMO_SHORT_FACES == 2
                    // Ten slots, eight ahead. A wrapped destination belongs
                    // to g-2. Gathering g-1 already proved all W1 workers
                    // had consumed it before this iteration issued the reads.
                    // The gather barrier now covers both input streams.
                    publish(4, 0, bank);
#elif defined(NEMO_OVERLAP_SCATTER)
                    // The first eight latents used reorder() above. From
                    // here on the tilizer can run while we scatter g-1.
                    cb_push_back(25, 4);
                    if (g == 0) {
                        release_latent();
                    }
#else
                    reorder(g + lead);
#endif
                }
            }
#ifdef NEMO_HANDOFF_BANKS
            if (handoff && future >= 5 && future < groups) {
                if (future == 5) {
                    // Wait for the first full lap from the other RISC.
                    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 3);
                }
                // Five slots. Reusing future-5 requires at most g-1.
                cb_reserve_back(NEMO_HANDOFF_CB, 96);
                const uint32_t id = record(future)[0];
#ifdef NEMO_SHORT_REUSE
                const bool fetch = record(future - 5)[0] != id;
#else
                constexpr bool fetch = true;
#endif
                if (fetch) {
                    const auto chunk = get_arg_val<uint32_t>(22 + id / 64);
                    const auto src = get_noc_addr_from_bank_id<true>(bank, chunk) + (id % 64) * 96 * 896;
                    plane_dma::issue<NEMO_HANDOFF_CB>(src);
                }
            }
#endif
        }
        stalls.charge(3);
        if (t < lag) {
            continue;
        }
#ifdef NEMO_EARLY_GATHER
        if constexpr (k == 24 || point == 2) {
            gather_next(t + 1);
        }
#endif
        if constexpr (k == 24) {
#ifdef NEMO_PUSH_DEFER
            // Fence after gathering the next input. Keep the source
            // live, and withhold the arrivals until all writes drain.
            if (t > lag) {
                finish_push();
                stalls.charge(5);
            }
#endif
#ifdef NEMO_GROUP_BATCH
            const uint32_t n = collect_batch(t - lag);
            stalls.charge(4);
            publish_batch(n);
#else
            cb_wait_front(16, 4);
            stalls.charge(4);
#ifdef NEMO_FEED
            for (uint32_t j = 0; j < 4; ++j) {
                feeder(j, 2 + (t - lag) % NEMO_FEED, 1);
            }
#endif
#ifdef NEMO_PUSH_W1
            direct_w1::send(bank, t - lag, groups);
            stalls.charge(3);  // W1 credit waits and packet issue. Bucket 5 retains fence and publication.
#endif
#ifdef NEMO_PUSH_DEFER
            if (t + 1 == groups + lag) {
                finish_push();
            }
#else
#ifdef NEMO_PUSH_W1
            noc_async_write_barrier();
#endif
            publish(4, 0, bank);
            cb_pop_front(16, 4);
#endif
#endif
        } else {
            const auto g = t - lag;
#ifdef NEMO_READER_STORE
            // W2 input g no longer depends on CB17. Allow one pending
            // output, then release only groups whose stores have drained.
            static_assert(lag == 0);
            if (g) {
                noc_semaphore_wait_min(reader_store::signal(), g);
                ready(assignment::index(stream, g));
            }
            if (g + 1 == groups) {
                noc_semaphore_wait_min(reader_store::signal(), groups);
                ready(assignment::index(stream, groups));
            }
            stalls.charge(4);
#else
#ifdef NEMO_SCATTER_AHEAD
            if (t == groups) {
                send_previous(t);
            }
            retire(g);
#else
#if NEMO_OVERLAP_SCATTER == 2
            // CB17 has two slots. Keep the old scatter alive across the
            // next gather and drain it before waiting for another result.
            // CB0[g+1] needs at most input g-1 retired, which precedes
            // packing the old output. No wait depends on a third slot.
            if (g && t < groups) {
                retire(g - 1);
                stalls.charge(5);
            }
#endif
            cb_wait_front(17, 3);
            stalls.charge(4);
            auto entry = record(g);
#ifdef NEMO_WIDE_PLAN
            const lane_plan::Destinations destinations(entry[1]);
            const uint32_t n = destinations.count;
#else
            const uint32_t n = (NEMO_TIMING_MASK & 32) && g >= ring ? 0 : entry[1];
#endif
#if NEMO_PRODUCT_DMA & 1
            products.scatter(entry, n, get_read_ptr(17));
#else
            for (uint32_t i = 0; i < n; ++i) {
#ifdef NEMO_WIDE_PLAN
                const uint32_t target = destinations.get(i, entry[2 + i]);
#else
                const uint32_t target = entry[2 + i];
#endif
#ifdef NEMO_HOLD_PRODUCTS
                // The eight receivers own rows modulo eight, exactly
                // as in ready(). Preserve the same write barrier and
                // 24-producer release before reading any row in CB1.
                static_assert(rows == 128 && MOE_PACK_ROWS && NEMO_SHORT_ROUTE == 5);
                const auto row = target / 10;
                const auto peer = get_arg_val<uint32_t>(projection::tilers + 2 * (row % 8) + 1);
                const auto addr = remote(peer, weighted::product_ptr(row, target % 10) + 192 * bank);
#else
                auto addr = out.get_noc_addr(target) + 192 * bank;
#endif
#if MOE_PACK_ROWS
                noc_async_write_one_packet(get_read_ptr(17) + 192 * i, addr, 192);
#else
                uint32_t src = get_read_ptr(17) + row_offset(i);
                for (uint32_t j = 0; j < 3; ++j) {
                    noc_async_write_one_packet(src + j * bytes, addr + 64 * j, 32);
                    noc_async_write_one_packet(src + j * bytes + 512, addr + 64 * j + 32, 32);
                }
#endif
            }
#endif
#ifdef NEMO_EARLY_GATHER
            if constexpr (point != 2) {
                gather_next(t + 1);
            }
#endif
#ifdef NEMO_OVERLAP_SCATTER
            stalls.charge(5);
            if (t + lead < groups) {
                release_latent();
            }
            stalls.charge(3);
            // No gather on t == groups. Fence both of the final
            // scatters in the iterations that issue them.
            if (NEMO_OVERLAP_SCATTER == 1 || t + 1 >= groups) {
                retire(g);
            }
#else
            if (!pending_store || g + 1 == groups) {
                retire(g);
            }
#endif
#endif
#endif
        }
        stalls.charge(5);
    }
    if constexpr (deferred_ack) {
        noc_async_atomic_barrier();
    }
#ifdef NEMO_FEED
    if constexpr (k == 24) {
        for (uint32_t j = 0; j < 8; ++j) {
            noc_semaphore_wait_min(count(j), groups);
        }
    }
#endif
    stalls.finish(groups);
#endif  // NEMO_GROUP_CAST
#endif
    events::stamp(7);
#ifdef NEMO_MOE_STALLS
    if constexpr (k == 24) {
        events::flush(32 + bank * 3 + lane);
    }
#endif
    if (slot == 0) {
        events::flush(k == 24 ? 2 : 3);
    }
#ifdef MOE_PAYLOAD
    if constexpr (k == 32) {
#ifdef NEMO_STREAM_TAIL
        ready(records[0]);
#ifdef NEMO_PROMPT_EVENTS
        events::flush(8 + slot);
#endif
#else
        projection::signal(projection::workers, projection::helpers, 6);
#endif
    }
#endif
}
