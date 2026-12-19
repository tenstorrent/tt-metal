// SPDX-License-Identifier: Apache-2.0
#include "prompt_rows.hpp"
#include "../../terminal/prompt_residual.hpp"
#include "api/dataflow/dataflow_api.h"
#include "shared_width.hpp"
#include "events.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "../topk.hpp"
#include "weighted_io.hpp"
#ifdef NEMO_SHORT_ROUTE
#include "short_routes.hpp"
#endif

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t helpers = get_compile_time_arg_val(1);
constexpr uint32_t links = get_compile_time_arg_val(2);
constexpr uint32_t packets = get_compile_time_arg_val(3);
constexpr auto a = TensorAccessorArgs<4>();
constexpr uint32_t senders = 18, plan = senders + links, gated = plan + 1, shared = gated + 40;
uint64_t peer(uint32_t index, uint32_t ptr) {
    uint32_t xy = get_arg_val<uint32_t>(index);
    return get_noc_addr(xy >> 16, xy & 65535, ptr);
}
void notify(uint32_t base, uint32_t n, uint32_t sem, uint32_t amount = 1) {
    for (uint32_t j = 0; j < n; ++j) {
        noc_semaphore_inc(peer(base + j, get_semaphore(sem)), amount);
    }
    noc_async_atomic_barrier();
}
void wait(uint32_t sem, uint32_t n) {
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), n);
}
#ifdef NEMO_NORM_L1
inline void notify_expansion(uint32_t sem, uint32_t amount = 1) {
#ifdef NEMO_SPLIT_EXPAND
    // The helper's peer list holds W1 workers, 16 shortcut tilers,
    // then W2 workers. The same semaphore numbers are free on W2.
    constexpr auto partners = shared + shared_workers + 16;
    static_assert(rows == 4096 && helpers == 16 && shared_workers == 16 && links == 2);
    for (uint32_t j = 0; j < shared_workers; ++j) {
        noc_semaphore_inc(peer(shared + j, get_semaphore(sem)), amount);
        noc_semaphore_inc(peer(partners + j, get_semaphore(sem)), amount);
    }
    noc_async_atomic_barrier();
#else
    notify(shared, shared_workers, sem, amount);
#endif
}
#endif
}  // namespace

#ifdef NEMO_FEED
#include "feeder.hpp"
#endif

#ifdef NEMO_FOURTH_START
#include "fourth_io.hpp"
#endif
void kernel_main() {
    events::stamp(0);
    uint32_t first = get_arg_val<uint32_t>(0);
#if !defined(NEMO_SHORTCUT_ONLY) && !defined(NEMO_TWIN_SPARE)
    notify(senders, links, 5);
#endif
    cb_reserve_back(6, 1);
    auto scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t j = 0; j < 512; ++j) {
        scale[j] = j % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
#if NEMO_RESIDUAL_STREAM == 1
    // The NCRISC fills both CB3 passes in order. Only the final
    // combination ever uses CB14, which remains on the writer.
    static_assert(rows == 4096 && helpers == 16 && NEMO_SIDE_SHORTCUT && NEMO_MIX_PIPELINE);
    static_assert(NEMO_COMBINE_PIPELINE && NEMO_EXPANDED_L1 && NEMO_EXPAND_ROWS == 64);
    auto read_res = [](uint32_t, uint32_t) {};
#else
    auto read_res = [&](uint32_t base, uint32_t row) {
        const auto src = TensorAccessor(a, base, residual_bytes);
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(src.get_noc_addr(row * 3 + j), get_write_ptr(3) + j * residual_bytes, residual_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
    };
#endif
#ifdef NEMO_SIDE_SHORTCUT
    constexpr uint32_t first_pass = 1;
#else
    constexpr uint32_t first_pass = 0;
#endif
#ifdef NEMO_SHORTCUT_ONLY
    constexpr uint32_t passes = 1;
#else
    constexpr uint32_t passes = 2;
#endif
    for (uint32_t pass = first_pass; pass < passes; ++pass) {
        auto gamma = TensorAccessor(a, get_arg_val<uint32_t>(5 + pass), 6144);
        cb_reserve_back(5, 3);
        noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
        noc_async_read_barrier();
        cb_push_back(5, 3);
        auto x = TensorAccessor(a, get_arg_val<uint32_t>(3 + pass), 6144);
#if NEMO_EARLY_SHARED == 2 || defined(NEMO_ASSIST_INPUT)
        static_assert(helpers == 16 && rows == 4096);
        constexpr uint32_t input_workers = 24;
#elif defined(NEMO_TWIN_MAIN) || defined(NEMO_TWIN_SPARE) || (defined(NEMO_EARLY_SHARED) && defined(NEMO_SHORTCUT_ONLY))
        constexpr uint32_t input_workers = 2 * helpers;
#else
        constexpr uint32_t input_workers = helpers;
#endif
#ifdef NEMO_TWIN_SPARE
        const auto begin = first + helpers;
#else
        const auto begin = first;
#endif
        for (uint32_t row = begin; row < rows; row += input_workers) {
#ifdef NEMO_MIX_PIPELINE
            // CB3 holds two rows. Let math consume this row while
            // the writer fetches the next, including all residual planes.
            if (row == begin) {
                read_res(get_arg_val<uint32_t>(1 + pass), row);
            }
            if (row + input_workers < rows) {
                read_res(get_arg_val<uint32_t>(1 + pass), row + input_workers);
            }
#else
            read_res(get_arg_val<uint32_t>(1 + pass), row);
#endif
            cb_wait_front(10, 3);
            noc_async_write(get_read_ptr(10), x.get_noc_addr(row), 6144);
            noc_async_write_barrier();
            cb_pop_front(10, 3);
#ifdef NEMO_SHARED_PREFIX
            // The regular 256-row ready words on W1 occupy 8..11.
            // The first sixteen 128-row panels have private words 12..15.
            static_assert(rows == 4096 && helpers == 16 && shared_workers == 16);
            if (pass == 1 && row < shared_prefix && row % 128 + helpers >= 128) {
                const auto p = row / 128;
                notify(shared, shared_workers, 12 + p / 4, 1u << (8 * (3 - p % 4)));
            }
#endif
#ifdef NEMO_SHARED_PANELS
            if (pass == 1 && (row % 128 + input_workers >= 128 || row + input_workers >= rows)) {
                const uint32_t p = row / 128;
                notify(shared, shared_workers, 8 + p / 4, 1u << (8 * (3 - p % 4)));
            }
#endif
#ifdef NEMO_SHORTCUT_PANELS
            // The final producer for a partial panel need not have index
            // input_workers-1. Notify once per helper whose stripe is nonempty.
#ifdef NEMO_SHORT_PANEL
            constexpr uint32_t input_panel = NEMO_SHORT_PANEL;
            static_assert(rows == 128 && helpers == 16 && (input_panel == 32 || input_panel == 64));
#else
            constexpr uint32_t input_panel = rows > 2048 ? 256 : 128;
#endif
#ifdef NEMO_EARLY_SHARED
            // Spares own counters 4..7 for incoming readout panels.
            // Counters 8..11 acknowledge W1 delivery separately.
            if (pass == 1 && row % input_panel + input_workers >= input_panel) {
                const uint32_t panel = row / input_panel;
                notify(shared + shared_workers + 16, 16, 4 + panel / 4, 1u << (8 * (3 - panel % 4)));
            }
#endif
            if (pass == 0 && (row % input_panel + input_workers >= input_panel || row + input_workers >= rows)) {
                uint32_t panel = row / input_panel;
#ifdef NEMO_L1_PROJECTION
                notify(shared + shared_workers, 16, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
#else
                notify(gated, 40, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
#endif
            }
#endif
        }
        events::stamp(1 + pass);
        if (pass == 0) {
#ifndef NEMO_SHORTCUT_PANELS
            notify(gated, 40, 0);
#endif
        } else {
#if !defined(NEMO_SHARED_PANELS) && !defined(NEMO_EARLY_SHARED)
            notify(shared, shared_workers, 0);
#ifdef NEMO_STAGE_SHARED
            notify(shared + shared_workers + 16, 16, 0);
#endif
#endif
        }
    }
#if defined(NEMO_SHORTCUT_ONLY) || defined(NEMO_TWIN_SPARE)
#ifdef NEMO_PROMPT_EVENTS
    if (!first) {
        events::flush(56);
    }
#endif
#ifdef NEMO_SHORT_ROUTE
    static_assert(rows == 128 && helpers == 16 && shared_workers == 16 && links == 2);
    short_routes::select<2, 4, 7>(first, get_arg_val<uint32_t>(plan), get_write_ptr(22));
#elif defined(NEMO_FEED)
    feed_latents(first);
#elif defined(NEMO_STAGE_SHARED)
    // All shortcut workers have identical local CB addresses. Publish
    // the start of the 512-row ring before the first ready count.
    static_assert(shared_workers == 16);
    constexpr uint32_t shared_panel = rows > 2048 ? 256 : 128;
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(4), 6144);
    if (!first) {
        notify(shared, shared_workers, 3, get_write_ptr(27));
    }
#ifndef NEMO_EARLY_SHARED
    wait(0, 16);
#endif
    for (uint32_t base = 0; base < rows; base += shared_panel) {
        const uint32_t p = base / shared_panel;
#ifdef NEMO_EARLY_SHARED
        // The paired input path also receives eight completions per
        // panel from the workers that will later consume the tiles.
        constexpr auto sources = NEMO_EARLY_SHARED == 2 ? 24 : 16;
        const uint32_t ready = (sources * 0x01010101u) & (~0u << (8 * (3 - p % 4)));
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4 + p / 4)), ready);
#endif
        if (base >= 512) {
            const uint32_t done = p - 512 / shared_panel;
            const uint32_t mask = 0x10101010u & (~0u << (8 * (3 - done % 4)));
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + done / 4)), mask);
        }
        const auto end = base + shared_panel < rows ? base + shared_panel : rows;
        for (uint32_t row = base; row < end; row += 32) {
            cb_reserve_back(25, 6);
            const auto dst = get_write_ptr(25);
            for (uint32_t j = 0; j < 32 && row + j < end; ++j) {
                noc_async_read_one_packet(x.get_noc_addr(row + j) + first * 384, dst + j * 384, 384);
            }
            noc_async_read_barrier();
            cb_push_back(25, 6);
        }
        const uint32_t tiles = ((end - base + 31) / 32) * 6;
        cb_wait_front(27, tiles);
        notify(shared, shared_workers, 8 + p / 4, 1u << (8 * (3 - p % 4)));
        cb_pop_front(27, tiles);
    }
#endif
#ifdef NEMO_FOURTH_START
    fourth::exchange(first);
#endif
    return;
#endif
#ifndef NEMO_PARALLEL_ROUTE
    auto bias = TensorAccessor(a, get_arg_val<uint32_t>(7), 2048);
    auto scores = TensorAccessor(a, get_arg_val<uint32_t>(8), 2048);
#endif
#if !defined(NEMO_PARALLEL_ROUTE) || !defined(NEMO_OVERLAP_SUM) || !defined(NEMO_STREAM_TAIL)
    auto selected = TensorAccessor(a, get_arg_val<uint32_t>(9), 128);
#endif
#if !defined(NEMO_OVERLAP_SUM) || !defined(NEMO_STREAM_TAIL)
    auto products = TensorAccessor(a, get_arg_val<uint32_t>(10), 2048);
    auto partial = TensorAccessor(a, get_arg_val<uint32_t>(11), 8192);
#endif
#ifdef NEMO_NORM_L1
    // Every helper has the same eight-page CB15 base. Send it once,
    // before any expansion worker receives the first normalized panel.
    static_assert(helpers == 16 && shared_workers == 16 && NEMO_MOE_WINDOW == 128 && rows == prompt_rows::local);
    if (!first) {
        notify_expansion(2, get_read_ptr(15));
#ifdef NEMO_EXPANDED_L1
        // CB14 holds all eight 6144-byte rows for this helper. W1's
        // semaphore 7 holds the address for the entire kernel.
        notify_expansion(7, get_write_ptr(14));
#endif
    }
#else
    auto normed = TensorAccessor(a, get_arg_val<uint32_t>(12), 2048);
#endif
#if !defined(NEMO_EXPANDED_L1) || defined(NEMO_CAPTURE_ROUTED)
    auto routed = TensorAccessor(a, get_arg_val<uint32_t>(13), 6144);
#endif
    auto update = TensorAccessor(a, get_arg_val<uint32_t>(14), 6144);
    auto out = TensorAccessor(a, get_arg_val<uint32_t>(15), residual_bytes);
    const uint32_t scratch = get_write_ptr(21);
#ifndef NEMO_PARALLEL_ROUTE
    noc_async_read(bias.get_noc_addr(0), scratch, 2048);
#endif
    cb_reserve_back(16, 1);
    noc_async_read(peer(17, get_arg_val<uint32_t>(16)), get_write_ptr(16), 2048);
    noc_async_read_barrier();
    cb_push_back(16, 1);
#ifndef NEMO_PARALLEL_ROUTE
    auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 4096);
    for (uint32_t j = 0; j < 32; ++j) {
        record[j] = 0;
    }
    wait(4, 40);
    events::stamp(3);
    for (uint32_t row = first; row < rows; row += helpers) {
        noc_async_read(scores.get_noc_addr(row), scratch + 2048, 2048);
        noc_async_read_barrier();
        select_experts(scratch);
        noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
        noc_async_write_barrier();
    }
    events::stamp(4);
    notify(plan, 1, 4);
#endif
#ifndef NEMO_OVERLAP_SUM
    weighted::zero_pad();
#endif
#ifndef NEMO_STREAM_TAIL
    wait(6, 24);
#endif
#ifdef NEMO_PARALLEL_ROUTE
    constexpr uint32_t last = 3;
#else
    constexpr uint32_t last = 5;
#endif
    events::stamp(last);
#ifndef NEMO_STREAM_TAIL
    for (uint32_t row = first; row < rows; row += helpers) {
        weighted::row(row, selected, products, partial, scratch);
    }
    events::stamp(last + 1);
    notify(senders, links, 6);
#endif
    constexpr uint32_t panel = NEMO_MOE_WINDOW;
    auto normalize = [&](uint32_t base) {
        const uint32_t end = base + panel < rows ? base + panel : rows;
#ifndef NEMO_MOE_HALF_RECEIVE
        const uint32_t completed = (end + helpers - 1 - first) / helpers;
        const uint32_t window = completed - base / helpers;
#endif
#if defined(NEMO_STREAM_TAIL) && !defined(NEMO_OVERLAP_SUM)
        static_assert(panel == 128 && helpers == 16);
        uint32_t p = base / panel;
        uint32_t shift = 8 * (3 - p % 4);
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
        noc_semaphore_wait_min(flag, 24 * (0x01010101u & (~0u << shift)));
        for (uint32_t row = base + first; row < end; row += helpers) {
            weighted::row(row, selected, products, partial, scratch);
        }
        notify(senders, links, p / 4, 1u << shift);
        if (!base) {
            events::stamp(last + 1);
        }
#endif
        // A later window can arrive first. Count one complete group of
        // packets per slot, including the empty lanes of a partial tail.
        const uint32_t generation = base / 256;
#ifdef NEMO_MOE_HALF_RECEIVE
        // Consume four complete rows per helper from each 64-row burst.
        // The sender cannot reuse either half until the whole combine
        // returns its ordinary credit. CB4 still holds two 128-row panels.
        static_assert(panel == 128 && helpers == 16 && rows == 4096 && NEMO_NORM_PREFIX == 64);
        auto receive_half = [&](uint32_t row) {
            wait(row % 256 / 64, (generation + 1) * 4 * (1 + 3 * packets));
            cb_reserve_back(4, 64);
            cb_push_back(4, 64);
        };
        receive_half(base);
#else
        const uint32_t slot = base % 256 / panel;
        wait(slot, (generation * (panel / 16) + window) * (1 + 3 * packets));
        if (base == 0) {
            events::stamp(last + 2);
        }
        if (first == 0) {
            if constexpr (panel == 128 || (rows == 128 && panel == 32)) {
                events::stamp(8 + base / (rows > 2048 ? 256 : panel));
            }
        }
        if (window) {
            cb_reserve_back(4, window * 16);
            cb_push_back(4, window * 16);
        }
#endif
        for (uint32_t row = base + first; row < end; row += helpers) {
            cb_wait_front(15, 1);
#ifndef NEMO_NORM_L1
            noc_async_write(get_read_ptr(15), normed.get_noc_addr(row), 2048);
            noc_async_write_barrier();
#endif
            // In L1 mode the next panel cannot start until every
            // expansion worker has consumed all eight current pages.
            cb_pop_front(15, 1);
#ifdef NEMO_NORMALIZE_HALF
            // No helper can return to this semaphore until all 16
            // expansion workers have consumed both halves. Keep the
            // two halves independent when one helper is late.
            static_assert(panel == 128 && rows % panel == 0 && helpers == 16);
            static_assert(NEMO_NORMALIZE_HALF == 32 || NEMO_NORMALIZE_HALF == 64);
            if (row == base + NEMO_NORMALIZE_HALF - helpers + first) {
                notify(shared, shared_workers, 6);
            }
#elif defined(NEMO_NORM_PREFIX)
            // Semaphore 5 on W1 covers only the first two or four
            // pages from each helper. Semaphore 6 still covers all
            // eight pages, and 7 remains the CB14 base address.
            static_assert(rows == prompt_rows::local && panel == 128 && helpers == 16 && shared_workers == 16);
            static_assert(NEMO_NORM_PREFIX == 32 || NEMO_NORM_PREFIX == 64);
            if (row == base + NEMO_NORM_PREFIX - helpers + first) {
                notify_expansion(5);
#ifdef NEMO_MOE_HALF_RECEIVE
                // Preserve the receipt timestamps at the complete panel.
                receive_half(base + 64);
                if (base == 0) {
                    events::stamp(last + 2);
                }
                if (first == 0) {
                    events::stamp(8 + base / 256);
                }
#endif
            }
#endif
        }
        if (first == 1) {
            if constexpr (panel == 128 || (rows == 128 && panel == 32)) {
                events::stamp(8 + base / (rows > 2048 ? 256 : panel));
            }
        }
#ifdef NEMO_NORMALIZE_HALF
        notify(shared, shared_workers, 7);
#elif defined(NEMO_PAIR_TAIL)
        notify(shared, shared_workers, 6 + slot);
#elif defined(NEMO_NORM_L1)
        notify_expansion(6);
#else
        notify(shared, shared_workers, 6);
#endif
        if (base == 0) {
            events::stamp(last + 3);
        }
    };
#ifdef NEMO_EXPAND_ROWS
    constexpr uint32_t release = NEMO_EXPAND_ROWS;
#else
    constexpr uint32_t release = panel;
#endif
#if NEMO_RESIDUAL_STREAM == 2
    // Prime two residuals before the first expansion arrives. After
    // each output row, issue its successor two positions ahead while
    // the current update and residual are draining on the write port.
    static_assert(rows == 4096 && helpers == 16 && NEMO_SIDE_SHORTCUT && NEMO_MIX_PIPELINE);
    static_assert(NEMO_COMBINE_PIPELINE && NEMO_EXPANDED_L1 && NEMO_EXPAND_ROWS == 64);
    auto residual = TensorAccessor(a, get_arg_val<uint32_t>(2), residual_bytes);
    read_res(get_arg_val<uint32_t>(2), first);
    read_res(get_arg_val<uint32_t>(2), first + helpers);
#endif
    auto combine = [&](uint32_t base) {
        const uint32_t end = base + release < rows ? base + release : rows;
#ifdef NEMO_SPLIT_EXPAND
        // A split half has 32 producers. A helper can enter the next
        // panel only after consuming both halves of the current one.
        static_assert(panel == 128 && release == 64);
        wait(4 + base % panel / release, expansion::producers(base));
#elif defined(NEMO_EXPAND_ROWS)
        wait(4 + base % panel / release, shared_workers * (1 + base / panel));
#elif defined(NEMO_PAIR_TAIL)
        const uint32_t slot = base % 256 / panel;
        wait(7 - slot, shared_workers * (1 + base / 256));
#else
        wait(7, shared_workers * (1 + base / panel));
#endif
        auto load = [&](uint32_t row) {
            cb_reserve_back(14, 3);
#ifdef NEMO_EXPANDED_L1
            // All 16 producers have drained both writes for every
            // stripe in this half. No producer can enter the next panel
            // until all helpers complete this combine and normalize again.
            static_assert(panel == 128 && release == 64 && rows == prompt_rows::local);
#ifdef NEMO_CAPTURE_ROUTED
            // Preserve the checked intermediate from the actual CB14
            // input to combine. The timed program omits this copy.
            noc_async_write(get_write_ptr(14), routed.get_noc_addr(row), 6144);
            noc_async_write_barrier();
#endif
#else
            noc_async_read(routed.get_noc_addr(row), get_write_ptr(14), 6144);
#endif
#if NEMO_RESIDUAL_STREAM != 2
            read_res(get_arg_val<uint32_t>(2), row);
#endif
            cb_push_back(14, 3);
        };
        for (uint32_t row = base + first; row < end; row += helpers) {
#ifdef NEMO_COMBINE_PIPELINE
            // At most two expanded inputs have been published. Thus
            // combine cannot overwrite either UPDATE slot before we
            // finish reading it. Keep slot phase across short panels.
            if (row == base + first) {
                load(row);
            }
            if (row + helpers < end) {
                load(row + helpers);
            }
            const uint32_t offset = 6144 * ((row / helpers) & 1);
#else
            load(row);
            constexpr uint32_t offset = 0;
#endif
            cb_wait_front(12, 9);
#if NEMO_RESIDUAL_STREAM == 2
            // The TRISCs release this row's CB3 after publishing CB12.
            // The following row already has its operand, even across
            // a 64-row release boundary or 128-row receive boundary.
            const uint32_t next = row + 2 * helpers;
            if (next < rows) {
                cb_reserve_back(3, 9);
                for (uint32_t j = 0; j < 3; ++j) {
                    noc_async_read(
                        residual.get_noc_addr(next * 3 + j), get_write_ptr(3) + j * residual_bytes, residual_bytes);
                }
            }
#endif
            noc_async_write(get_write_ptr(13) + offset, update.get_noc_addr(row), 6144);
            for (uint32_t j = 0; j < 3; ++j) {
                noc_async_write(get_read_ptr(12) + residual_bytes * j, out.get_noc_addr(row * 3 + j), residual_bytes);
            }
#if NEMO_RESIDUAL_STREAM == 2
            if (next < rows) {
                noc_async_read_barrier();
                cb_push_back(3, 9);
            }
#endif
            noc_async_write_barrier();
            cb_pop_front(12, 9);
        }
        if (first == 2) {
            if constexpr (panel == 128 || (rows == 128 && panel == 32)) {
                events::stamp(8 + base / (rows > 2048 ? 256 : panel));
            }
        }
#ifdef NEMO_HALF_CREDIT
        // The helper issues a credit only after reading the entire
        // 64-row half, combining and draining its final residual write.
        static_assert(panel == 128 && release == 64 && rows == 4096 && links == 2);
        if (base % panel == 0 && base + 256 < rows) {
            notify(senders, links, 7);
        }
#endif
        if (base % panel + release == panel && base + 256 - (base % panel) < rows) {
#ifdef NEMO_PAIR_TAIL
            notify(senders, links, 5 + 2 * slot);
#else
            notify(senders, links, 5);
#endif
        }
    };
#ifdef NEMO_PAIR_TAIL
    static_assert(panel == 128);
    constexpr uint32_t group = 2 * panel;
#else
    constexpr uint32_t group = panel;
#endif
    for (uint32_t base = 0; base < rows; base += group) {
        for (uint32_t w = base; w < base + group && w < rows; w += panel) {
            normalize(w);
        }
        for (uint32_t w = base; w < base + group && w < rows; w += release) {
            combine(w);
        }
    }
    events::stamp(last + 4);
    if (first == 0) {
        events::flush(0);
    } else if (first <= 2) {
        events::flush(5 + first);
    }
}
