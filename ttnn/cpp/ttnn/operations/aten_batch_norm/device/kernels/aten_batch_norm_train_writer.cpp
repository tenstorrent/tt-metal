// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm training writer (BRISC / NoC1), regimes train_outer_resident / train_outer_stream
// (op_design.md "Deferred regimes' cross-core contracts": the group gather).
//
// Block operations owned here:
//   send_channel_record — per owned channel c: the 16-B record {mean, invstd, running_mean_new,
//                         running_var_new} (element 0 of each cb_gather_values page) is written into
//                         slot c % 32 of group c / 32's gather page on that group's writer core (the owner
//                         of channel 32 * (c / 32)), then that core's arrival semaphore is incremented.
//   store_out_block     — block_tiles whole out tiles of the channel (pages (n C + c) plane_tiles + l),
//                         async writes, one pop per block once the writes have left L1 (flush_per_block, lamp
//                         L6: the DRAM acks are awaited once, at the end) or after a write barrier.
//   store_group         — group-writer cores, after their own channels: wait until every record of
//                         their groups arrived; per group g write save_mean / save_invstd page g whole
//                         (row 0 = the 32 channels, lanes >= C and rows 1-31 zero) and, in train, the
//                         running-stat rows in place as two 16-channel face-row chunks (param dtype,
//                         lanes >= C zero; a chunk with no channel < C is not written). One writer per
//                         page, nothing else of the running stats is touched.
// The group-writer wait is the last thing a core does, and no core waits on anything remote before it,
// so the gather cannot deadlock.
//
// train_split_combine (split_mode): a core's unit is slices (c, i_lo, i_count) of one or more channels; per slice
// it sends the 16-B record {S1/n, S2/n} (cb_moments_raw, from compute) into its slot of the channel root's moments
// inbox + the root's SEM_MOMENTS; as a root it waits for every slice record of the channels it roots, adds each
// channel's records (fp32, slice order) into cb_moments_sum for its compute, and returns the channel's (scale, shift)
// (cb_channel_scalars, from compute) to every slice core's scalars inbox + that core's SEM_SCALARS, then sends the
// channel's group record as above; finally it waits for its own slices' (scale, shift) (cb_part_scalars to compute)
// and writes the slices' out tiles. Every core sends all its slice records before it waits on anything remote, and
// every root returns scalars before it waits for its own: deadlock-free.
//
// train_rowcol (layout last / second_last): a core owns whole 32-channel blocks, and block b is exactly save page /
// running-stat page b, so there is no gather: per block the 32 records are read straight from the block's vector
// tiles (row 0 / column 0 of each cb_gather_values page) into a local record page and store_group writes them.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "channel_window.hpp"
#include "bn_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {

constexpr uint32_t RECORD_MEAN = 0;
constexpr uint32_t RECORD_INVSTD = 1;
constexpr uint32_t RECORD_RMEAN = 2;
constexpr uint32_t RECORD_RVAR = 3;
constexpr uint32_t ROWS_CHUNK_BYTES = 64;  // one 16-channel chunk of a running stat (bf16 32 B, fp32 64 B)

// fp32 -> bf16, round to nearest even (NaN kept quiet).
FORCE_INLINE uint32_t fp32_to_bf16_bits(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return (bits >> 16) | 0x40u;
    }
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}

}  // namespace

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py, _train_writer_ct) ----
    namespace ct = ::aten_batch_norm::train_writer_ct;
    namespace rt = ::aten_batch_norm::train_writer_rt;
    namespace common = ::aten_batch_norm::train_writer_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);
    constexpr uint32_t num_channels = get_compile_time_arg_val(ct::NUM_UNITS);
    constexpr uint32_t channel_tiles = get_compile_time_arg_val(ct::CHANNEL_TILES);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(ct::OUT_PAGE_BYTES);
    constexpr uint32_t save_page_bytes = get_compile_time_arg_val(ct::SAVE_PAGE_BYTES);
    constexpr bool has_stats = get_compile_time_arg_val(ct::HAS_STATS) != 0;
    constexpr uint32_t stat_elem_bytes = get_compile_time_arg_val(ct::STAT_ELEM_BYTES);
    constexpr uint32_t stat_page_bytes = get_compile_time_arg_val(ct::STAT_PAGE_BYTES);
    constexpr uint32_t num_gather_values = get_compile_time_arg_val(ct::NUM_GATHER_VALUES);
    constexpr uint32_t gather_value_page_bytes = get_compile_time_arg_val(ct::GATHER_VALUE_PAGE_BYTES);
    constexpr uint32_t arrivals_sem_id = get_compile_time_arg_val(ct::ARRIVALS_SEM_ID);
    constexpr uint32_t layout = get_compile_time_arg_val(ct::LAYOUT);      // bn::LAYOUT_*
    constexpr uint32_t channels = get_compile_time_arg_val(ct::CHANNELS);  // x.shape[1] (num_channels counts units)
    constexpr bool flush_per_block = get_compile_time_arg_val(ct::FLUSH_PER_BLOCK) != 0;  // lamp L6
    constexpr bool split_mode = get_compile_time_arg_val(ct::SPLIT_MODE) != 0;            // train_split_combine
    constexpr uint32_t out_ring_tiles = get_compile_time_arg_val(ct::OUT_RING_TILES);     // cb_out_tiles capacity
    constexpr uint32_t moments_sem_id = get_compile_time_arg_val(ct::MOMENTS_SEM_ID);
    constexpr uint32_t scalars_sem_id = get_compile_time_arg_val(ct::SCALARS_SEM_ID);
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto save_mean_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto save_invstd_args = TensorAccessorArgs<save_mean_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rmean_args = TensorAccessorArgs<save_invstd_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rvar_args = TensorAccessorArgs<rmean_args.next_compile_time_args_offset()>();

    constexpr uint32_t stat_face_bytes = bn::FACE_ELEMS * stat_elem_bytes;
    static_assert(split_mode || channel_tiles % block_tiles == 0, "block_tiles must divide channel_tiles");
    static_assert(bn::CHANNELS_PER_SLOT * 4 <= ROWS_CHUNK_BYTES, "a 16-channel chunk must fit its scratch slot");

    // ---- runtime args ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const uint32_t save_mean_addr = get_common_arg_val<uint32_t>(common::SAVE_MEAN_ADDR);
    const uint32_t save_invstd_addr = get_common_arg_val<uint32_t>(common::SAVE_INVSTD_ADDR);
    [[maybe_unused]] const uint32_t rmean_addr = get_common_arg_val<uint32_t>(common::RMEAN_ADDR);
    [[maybe_unused]] const uint32_t rvar_addr = get_common_arg_val<uint32_t>(common::RVAR_ADDR);
    const uint32_t c_lo = get_arg_val<uint32_t>(rt::C_LO);
    const uint32_t c_count = get_arg_val<uint32_t>(rt::C_COUNT);
    const uint32_t owned_first_group = get_arg_val<uint32_t>(rt::OWNED_FIRST_GROUP);
    const uint32_t owned_groups = get_arg_val<uint32_t>(rt::OWNED_GROUPS);
    const uint32_t expected_records = get_arg_val<uint32_t>(rt::EXPECTED_RECORDS);
    const uint32_t touched_first_group = get_arg_val<uint32_t>(rt::TOUCHED_FIRST_GROUP);
    constexpr uint32_t touched_args_base = rt::TOUCHED;  // (noc_x, noc_y, gather page) per touched group
    static_assert(rt::TOUCHED_WORDS == 3 && rt::SPLIT_PART_WORDS == 6, "writer tail layout");

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const auto save_mean_acc = TensorAccessor(save_mean_args, save_mean_addr, save_page_bytes);
    const auto save_invstd_acc = TensorAccessor(save_invstd_args, save_invstd_addr, save_page_bytes);
    [[maybe_unused]] const auto rmean_acc = TensorAccessor(rmean_args, rmean_addr, stat_page_bytes);
    [[maybe_unused]] const auto rvar_acc = TensorAccessor(rvar_args, rvar_addr, stat_page_bytes);

    Noc noc;
    Semaphore<> arrivals(arrivals_sem_id);
    // cb_stat_gather / cb_stat_rows are plain L1 regions (never pushed): the same address on every core.
    const uint32_t gather_l1 = get_write_ptr(bn::cb_stat_gather);
    const uint32_t record_l1 = get_write_ptr(bn::cb_stat_rows);
    volatile tt_l1_ptr uint32_t* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(record_l1);

    // Writer-private scratch: page 0 = save_mean tile, page 1 = save_invstd tile; rows 1-31 stay zero.
    uint32_t mean_tile_l1 = 0;
    uint32_t invstd_tile_l1 = 0;
    auto prepare_save_scratch = [&]() {
        cb_reserve_back(bn::cb_save_tiles, bn::SAVE_SCRATCH_PAGES);
        mean_tile_l1 = get_write_ptr(bn::cb_save_tiles);
        invstd_tile_l1 = mean_tile_l1 + save_page_bytes;
        CircularBuffer scratch(bn::cb_save_tiles);
        noc.async_write_zeros(scratch, bn::SAVE_SCRATCH_PAGES * save_page_bytes);
        noc.write_zeros_l1_barrier();
    };
    // Running-stat chunks after the outgoing record in cb_stat_rows: rm at +64, rv at +128.
    const uint32_t rm_chunk_l1 = record_l1 + ROWS_CHUNK_BYTES;
    const uint32_t rv_chunk_l1 = record_l1 + 2 * ROWS_CHUNK_BYTES;

    // store_group: save_mean / save_invstd page g whole (row 0 = the group's 32 records, lanes >= C zero) and, in
    // train, the running-stat rows of page g in place as 16-channel face-row chunks.
    auto store_group = [&](uint32_t g, volatile tt_l1_ptr uint32_t* records) {
        MaybeDeviceZoneScope("writer_store_group");
        volatile tt_l1_ptr uint32_t* mean_tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mean_tile_l1);
        volatile tt_l1_ptr uint32_t* invstd_tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(invstd_tile_l1);
        const uint32_t c0 = g * bn::GROUP_CHANNELS;
        for (uint32_t lane = 0; lane < bn::GROUP_CHANNELS; ++lane) {
            const bool valid = c0 + lane < channels;
            // row 0: lanes 0..15 in face 0, lanes 16..31 in face 1
            const uint32_t at = lane < bn::FACE_DIM ? lane : bn::FACE_ELEMS + lane - bn::FACE_DIM;
            mean_tile[at] = valid ? records[lane * bn::RECORD_WORDS + RECORD_MEAN] : 0u;
            invstd_tile[at] = valid ? records[lane * bn::RECORD_WORDS + RECORD_INVSTD] : 0u;
        }
        noc_async_write(mean_tile_l1, save_mean_acc.get_noc_addr(g), save_page_bytes);
        noc_async_write(invstd_tile_l1, save_invstd_acc.get_noc_addr(g), save_page_bytes);

        if constexpr (has_stats) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t ch0 = c0 + h * bn::CHANNELS_PER_SLOT;
                if (ch0 >= channels) {
                    break;
                }
                for (uint32_t k = 0; k < bn::CHANNELS_PER_SLOT; ++k) {
                    const uint32_t lane = h * bn::CHANNELS_PER_SLOT + k;
                    const bool valid = ch0 + k < channels;
                    const uint32_t rm = valid ? records[lane * bn::RECORD_WORDS + RECORD_RMEAN] : 0u;
                    const uint32_t rv = valid ? records[lane * bn::RECORD_WORDS + RECORD_RVAR] : 0u;
                    if constexpr (stat_elem_bytes == 4) {
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm_chunk_l1)[k] = rm;
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rv_chunk_l1)[k] = rv;
                    } else {
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rm_chunk_l1)[k] =
                            static_cast<uint16_t>(fp32_to_bf16_bits(rm));
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rv_chunk_l1)[k] =
                            static_cast<uint16_t>(fp32_to_bf16_bits(rv));
                    }
                }
                constexpr uint32_t chunk_bytes = bn::CHANNELS_PER_SLOT * stat_elem_bytes;
                noc_async_write(rm_chunk_l1, rmean_acc.get_noc_addr(g) + h * stat_face_bytes, chunk_bytes);
                noc_async_write(rv_chunk_l1, rvar_acc.get_noc_addr(g) + h * stat_face_bytes, chunk_bytes);
                noc_async_writes_flushed();  // the chunk scratch is rewritten for the next chunk
            }
        }
        noc_async_writes_flushed();  // the save scratch is rewritten for the next group (acks: the final barrier)
    };

    // store_owned_groups (group-writer cores, channels outer): once every record of the owned groups has arrived,
    // their save pages and running-stat chunks. Polled between out blocks (try_store_owned_groups), so a group
    // writer stores them while its own out tiles stream instead of after them; the final call waits.
    bool groups_pending = layout == bn::LAYOUT_OUTER && owned_groups > 0;
    auto store_owned_groups = [&]() {
        invalidate_l1_cache();  // the records were NoC-written into this core's L1
        for (uint32_t j = 0; j < owned_groups; ++j) {
            store_group(
                owned_first_group + j,
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_l1 + j * bn::GROUP_RECORD_BYTES));
        }
        groups_pending = false;
    };
    auto try_store_owned_groups = [&]() {
        if (groups_pending && arrivals.value() >= expected_records) {
            store_owned_groups();
        }
    };

    if (layout != bn::LAYOUT_OUTER || groups_pending) {
        prepare_save_scratch();
    }

    // send_channel_record (channels outer): the channel's 16-B record {mean, invstd, rm_new, rv_new} (the first four
    // values of its derive tile in cb_gather_values) into slot c % 32 of its group writer's gather page, then that
    // core's arrival count.
    auto send_channel_record = [&](uint32_t c) {
        {
            MaybeDeviceZoneScope("writer_wait_derive");
            cb_wait_front(bn::cb_gather_values, 1);  // the channel's derive tile (bn::ChannelDerive layout)
        }
        MaybeDeviceZoneScope("writer_send_record");
        volatile tt_l1_ptr uint32_t* derived =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(bn::cb_gather_values));
        for (uint32_t k = 0; k < bn::RECORD_WORDS; ++k) {
            record[k] = k < num_gather_values ? derived[bn::derive_word(k)] : 0u;
        }
        cb_pop_front(bn::cb_gather_values, 1);
        const uint32_t arg = touched_args_base + 3 * (c / bn::GROUP_CHANNELS - touched_first_group);
        const uint32_t group_x = get_arg_val<uint32_t>(arg);
        const uint32_t group_y = get_arg_val<uint32_t>(arg + 1);
        const uint32_t group_page = get_arg_val<uint32_t>(arg + 2);
        const uint32_t slot_l1 =
            gather_l1 + group_page * bn::GROUP_RECORD_BYTES + (c % bn::GROUP_CHANNELS) * bn::RECORD_BYTES;
        noc_async_write(record_l1, get_noc_addr(group_x, group_y, slot_l1), bn::RECORD_BYTES);
        noc_async_write_barrier();  // the record has landed before the arrival is counted
        arrivals.up(noc, group_x, group_y, 1);
    };

    // store_out_range: n_tiles out tiles of unit c (its tiles i_lo ..), blocks of at most block_tiles; the out ring is
    // addressed by this kernel's own tile position (compute pushes per tile, so a ragged block may wrap the ring).
    const uint32_t out_ring_base = get_read_ptr(bn::cb_out_tiles);  // nothing pushed yet: the ring's start
    uint32_t out_pos = 0;
    auto store_out_range = [&](uint32_t c, uint32_t i_lo, uint32_t n_tiles) {
        MaybeDeviceZoneScope("writer_out");
        uint32_t image = i_lo / plane_tiles;
        uint32_t l = i_lo - image * plane_tiles;
        for (uint32_t done = 0; done < n_tiles;) {
            const uint32_t n = n_tiles - done < block_tiles ? n_tiles - done : block_tiles;
            {
                MaybeDeviceZoneScope("writer_wait_out");
                cb_wait_front(bn::cb_out_tiles, n);
            }
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t page = bn::x_page<layout>(image, c, l, num_channels, plane_tiles);
#ifndef BN_ABLATE_OUT_WRITES  // perf ablation (program descriptor ABLATE): the out payload stubbed, the sync kept
                noc_async_write(out_ring_base + out_pos * out_page_bytes, out_acc.get_noc_addr(page), out_page_bytes);
#endif
                if (++out_pos == out_ring_tiles) {
                    out_pos = 0;
                }
                if (++l == plane_tiles) {
                    l = 0;
                    ++image;
                }
            }
            if constexpr (flush_per_block) {
                noc_async_writes_flushed();  // the block's L1 has been read out: the slots can be refilled
            } else {
                noc_async_write_barrier();
            }
            // One page at a time: train_split_combine's ragged slice blocks would otherwise pop across the out ring's
            // end (the CB ring-wrap invariant; --dev asserts in cb_pop_front since Refinement 5).
            for (uint32_t i = 0; i < n; ++i) {
                cb_pop_front(bn::cb_out_tiles, 1);
            }
            done += n;
            try_store_owned_groups();
        }
    };

    if constexpr (split_mode) {
        // ---- train_split_combine ----
        Semaphore<> moments_arrivals(moments_sem_id);
        Semaphore<> scalars_arrivals(scalars_sem_id);
        const uint32_t moments_inbox_l1 = get_write_ptr(bn::cb_moments_inbox);
        const uint32_t scalars_inbox_l1 = get_write_ptr(bn::cb_scalars_inbox);
        const uint32_t touched_count =
            c_count == 0 ? 0 : (c_lo + c_count - 1) / bn::GROUP_CHANNELS - c_lo / bn::GROUP_CHANNELS + 1;
        const uint32_t parts_base = touched_args_base + 3 * touched_count;
        const uint32_t num_parts = get_arg_val<uint32_t>(parts_base);
        constexpr uint32_t PART_ARGS = 6;  // c, i_lo, i_count, root_x, root_y, root_slot
        auto part_arg = [&](uint32_t j, uint32_t k) {
            return get_arg_val<uint32_t>(parts_base + 1 + PART_ARGS * j + k);
        };
        auto as_float = [](uint32_t bits) {
            float f;
            __builtin_memcpy(&f, &bits, sizeof(f));
            return f;
        };
        auto as_bits = [](float f) {
            uint32_t bits;
            __builtin_memcpy(&bits, &f, sizeof(bits));
            return bits;
        };
        // One 16-B record {v0, v1, 0, 0} from the record scratch to (x, y, l1), then the semaphore there.
        auto send_pair = [&](uint32_t v0, uint32_t v1, uint32_t x, uint32_t y, uint32_t l1, Semaphore<>& sem) {
            record[0] = v0;
            record[1] = v1;
            record[2] = 0u;
            record[3] = 0u;
            noc_async_write(record_l1, get_noc_addr(x, y, l1), bn::SPLIT_RECORD_BYTES);
            noc_async_write_barrier();  // landed before it is counted
            sem.up(noc, x, y, 1);
        };

        // 1) every slice's S1/n, S2/n to its channel's root
        for (uint32_t j = 0; j < num_parts; ++j) {
            {
                MaybeDeviceZoneScope("writer_wait_moments_raw");
                cb_wait_front(bn::cb_moments_raw, bn::STAT_PARTIAL_PAGES);
            }
            MaybeDeviceZoneScope("writer_send_moments");
            const uint32_t raw_l1 = get_read_ptr(bn::cb_moments_raw);
            const uint32_t s1 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw_l1);
            const uint32_t s2 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw_l1 + gather_value_page_bytes);
            cb_pop_front(bn::cb_moments_raw, bn::STAT_PARTIAL_PAGES);
            send_pair(
                s1,
                s2,
                part_arg(j, 3),
                part_arg(j, 4),
                moments_inbox_l1 + part_arg(j, 5) * bn::SPLIT_RECORD_BYTES,
                moments_arrivals);
        }

        // 2) root: sum each rooted channel's slice records, hand them to compute, return its (scale, shift)
        uint32_t arg = parts_base + 1 + PART_ARGS * num_parts;
        const uint32_t expected_moments = get_arg_val<uint32_t>(arg++);
        if (c_count > 0) {
            {
                MaybeDeviceZoneScope("writer_root_wait_slices");
                moments_arrivals.wait_min(expected_moments);
            }
            MaybeDeviceZoneScope("writer_root_combine");
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* inbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(moments_inbox_l1);
            uint32_t slot = 0;
            for (uint32_t c = c_lo; c < c_lo + c_count; ++c) {
                const uint32_t slices = get_arg_val<uint32_t>(arg++);
                float s1 = 0.0f;
                float s2 = 0.0f;
                for (uint32_t q = 0; q < slices; ++q) {
                    s1 += as_float(inbox[(slot + q) * (bn::SPLIT_RECORD_BYTES / 4)]);
                    s2 += as_float(inbox[(slot + q) * (bn::SPLIT_RECORD_BYTES / 4) + 1]);
                }
                slot += slices;
                cb_reserve_back(bn::cb_moments_sum, bn::STAT_PARTIAL_PAGES);
                const uint32_t sum_l1 = get_write_ptr(bn::cb_moments_sum);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum_l1) = as_bits(s1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum_l1 + gather_value_page_bytes) = as_bits(s2);
                cb_push_back(bn::cb_moments_sum, bn::STAT_PARTIAL_PAGES);

                cb_wait_front(bn::cb_channel_scalars, 1);  // the channel's derive tile
                volatile tt_l1_ptr uint32_t* derived =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(bn::cb_channel_scalars));
                const uint32_t scale = derived[bn::derive_word(bn::DERIVE_SCALE)];
                const uint32_t shift = derived[bn::derive_word(bn::DERIVE_SHIFT)];
                cb_pop_front(bn::cb_channel_scalars, 1);
                for (uint32_t q = 0; q < slices; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(arg++);
                    const uint32_t py = get_arg_val<uint32_t>(arg++);
                    const uint32_t pslot = get_arg_val<uint32_t>(arg++);
                    send_pair(
                        scale, shift, px, py, scalars_inbox_l1 + pslot * bn::SPLIT_RECORD_BYTES, scalars_arrivals);
                }
                send_channel_record(c);
            }
        }

        // 3) this core's slices' (scale, shift), returned by their roots
        {
            MaybeDeviceZoneScope("writer_wait_scalars");
            scalars_arrivals.wait_min(num_parts);
        }
        invalidate_l1_cache();
        {
            volatile tt_l1_ptr uint32_t* inbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scalars_inbox_l1);
            cb_reserve_back(bn::cb_part_scalars, 1);
            volatile tt_l1_ptr uint32_t* page =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(bn::cb_part_scalars));
            for (uint32_t j = 0; j < num_parts; ++j) {
                page[2 * j] = inbox[j * (bn::SPLIT_RECORD_BYTES / 4)];
                page[2 * j + 1] = inbox[j * (bn::SPLIT_RECORD_BYTES / 4) + 1];
            }
            cb_push_back(bn::cb_part_scalars, 1);
        }

        // 4) the slices' out tiles
        for (uint32_t j = 0; j < num_parts; ++j) {
            store_out_range(part_arg(j, 0), part_arg(j, 1), part_arg(j, 2));
        }
    } else {
        for (uint32_t c = c_lo; c < c_lo + c_count; ++c) {
            if constexpr (layout != bn::LAYOUT_OUTER) {
                // ---- store_group of block c straight from its vector tiles (no gather) ----
                // One record page per block (Perf 1, rowcol_vector_chains): value k of channel `lane` at word
                // vec_lane_word(lane) + value_word(k): layout last row k; second_last column {0, 1, 16, 17}[k].
                auto value_word = [](uint32_t k) -> uint32_t {
                    if constexpr (layout == bn::LAYOUT_LAST) {
                        return k * bn::FACE_DIM;
                    } else {
                        return (k / 2) * bn::FACE_ELEMS + (k % 2);
                    }
                };
                {
                    MaybeDeviceZoneScope("writer_wait_derive");
                    cb_wait_front(bn::cb_gather_values, 1);
                }
                const uint32_t values_l1 = get_read_ptr(bn::cb_gather_values);
                volatile tt_l1_ptr uint32_t* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_l1);
                for (uint32_t lane = 0; lane < bn::GROUP_CHANNELS; ++lane) {
                    const uint32_t word = bn::vec_lane_word<layout>(lane);
                    for (uint32_t k = 0; k < bn::RECORD_WORDS; ++k) {
                        records[lane * bn::RECORD_WORDS + k] =
                            k < num_gather_values
                                ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(values_l1)[word + value_word(k)]
                                : 0u;
                    }
                }
                cb_pop_front(bn::cb_gather_values, 1);
                store_group(c, records);
            } else {
                send_channel_record(c);
            }
            store_out_range(c, 0, channel_tiles);
        }
    }
    if constexpr (flush_per_block) {
        MaybeDeviceZoneScope("writer_out_barrier");
        noc_async_write_barrier();  // every out write acknowledged before the group store / kernel end
    }

    // ---- the owned groups not stored yet (group-writer cores, channels outer) ----
    if (groups_pending) {
        {
            MaybeDeviceZoneScope("writer_wait_groups");
            arrivals.wait_min(expected_records);
        }
        store_owned_groups();
    }
    MaybeDeviceZoneScope("writer_final_barrier");
    noc_async_write_barrier();  // every write acknowledged before the kernel ends
    // No NoC atomic of this kernel may still be in flight when it returns: the firmware takes the NoC counters when
    // the next kernel starts, and a late atomic response would leave that kernel's count one short (its
    // noc_async_atomic_barrier would never return). The remote semaphore increments above are non-posted.
    noc.async_atomic_barrier();
}
