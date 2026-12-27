// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef MAMBA_FUSED_POST
#include "prompt_write.hpp"
#endif
#include "fabric.hpp"
#include "profile.hpp"
#include "mamba_lanes.hpp"

void kernel_main() {
#ifdef MAMBA_WIDE
    constexpr uint32_t mixer_bytes = 4096, planes = 2;
#else
    constexpr uint32_t mixer_bytes = 2048, planes = 1;
#endif
    const uint32_t core = get_arg_val<uint32_t>(0);
#ifdef SHARE_SCAN_DECAY
    const bool helper = decay_worker(core);
    const uint32_t head = helper ? core - decay_base : core / 2;
#else
    constexpr bool helper = false;
    const uint32_t head = core / 2;
#endif
#ifdef MAMBA_FUSED_POST
    uint32_t blocks = GROUPS * 4;
    constexpr uint32_t carry_arg = 34;
#else
    uint32_t blocks = get_arg_val<uint32_t>(1);
    constexpr uint32_t carry_arg = 19;
#endif
#ifdef COUNTED_SCAN
    cb_wait_front(24, 2);
    const auto* control = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(24));
    if (control[6] == 1 && control[2] >= 1 && control[2] <= counted_tokens) {
        blocks = (control[2] + 31) / 32;
    }
#elif defined(LOOKAHEAD_CONV)
    // Lookahead removes the X convolution on each state worker. Its
    // writer must still wait for metadata before the first dt gather.
    if (core < 32 || helper) {
        cb_wait_front(24, 2);
    }
#endif
#ifndef MAMBA_FUSED_POST
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 2048};
#endif
    const InterleavedAddrGen<true> state = {.bank_base_address = get_arg_val<uint32_t>(carry_arg), .page_size = 4096};
    bool saved = false;
    const uint32_t channel = core - scan_norm_offset;
    const auto snapshot = [&](uint32_t b) {
        const auto* meta = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(24));
        const int32_t save = meta[4];
        if (save > 0 && meta[5] == static_cast<int32_t>((b + 1) * 32) && b + 1 < blocks) {
            const uint32_t base = get_read_ptr(29 + (b % 2));
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_write_page((static_cast<uint32_t>(save) * 32 + core) * 4 + i, state, base + i * 4096);
            }
            saved = true;
        }
    };
    // Every channel worker has drained its CB20 reads before arriving
    // at the next first barrier. DEFER_SCAN_WRITE delays CB27 waits and
    // DRAM writes to overlap them with the following scan.
    const auto drain = [&](uint32_t b) {
        cb_wait_front(27, planes);
        stamp(6);
#ifdef MAMBA_FUSED_POST
#ifndef SPLIT_SCAN_NORM
        if (b % 4 == 0) {
            cb_reserve_back(49, 4);
        }
#endif
        const auto publish = [&](uint32_t row) {
            const uint32_t dst = get_write_ptr(49) + 2048 * (row % 4);
#ifdef SPLIT_SCAN_NORM
            noc_async_write(get_read_ptr(27), peer_addr(channel, dst), 2048);
#else
            noc_async_write(get_read_ptr(27), get_noc_addr(dst), 2048);
#endif
        };
#else
        const auto publish = [&](uint32_t row) {
            for (uint32_t plane = 0; plane < planes; ++plane) {
                noc_async_write_page((row * planes + plane) * 32 + channel, out, get_read_ptr(27) + 2048 * plane);
            }
        };
#endif
        publish(b);
#ifdef COUNTED_SCAN
        // Avoid stale padded operands downstream when skipping full blocks.
        if (b + 1 == blocks) {
            for (uint32_t extra = blocks; extra < counted_tokens / 32; ++extra) {
                publish(extra);
            }
        }
#endif
#ifndef SPLIT_SCAN_NORM
        // CB27 is pushed after this worker has updated the carry.
        snapshot(b);
#endif
        noc_async_write_barrier();
        cb_pop_front(27, planes);
    };
#ifdef PUSH_SCAN_BC
#ifdef ADVANCE_BC
    const bool advanced = core >= ADVANCE_BC && core < 48;
#else
    constexpr bool advanced = false;
#endif
    const auto send_bc = [&](uint32_t b) {
        // CB15 on these producers is never advanced. Alternate
        // destination halves because b-1 still consumes B and C
        // during its carry update after the second barrier. The
        // second barrier of b-1 required completed carries for b-2.
        const uint32_t dst = get_write_ptr(15) + ((b & 1) * 48 + core) * mixer_bytes;
#if PUSH_SCAN_BC == 1
#ifdef SHARE_SCAN_DECAY
        // Helpers always need B. Only matrix sharing also needs C.
        if (SHARE_SCAN_DECAY == 2 || core < 40) {
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t peer = decay_base + 8 * ((core / 4) % 2) + (i + core) % 8;
                noc_async_write(get_read_ptr(14), peer_addr(peer, dst), mixer_bytes);
            }
        }
#endif
#if SHARE_SCAN_DECAY == 2
        // With a shared W the state worker only consumes C.
        if (core >= 40)
#endif
        {
            constexpr uint32_t consumers = 16;
            const uint32_t base = ((core / 4) % 2) * consumers;
            for (uint32_t i = 0; i < consumers; ++i) {
                const uint32_t peer = base + (i + core) % consumers;
                noc_async_write(get_read_ptr(14), peer_addr(peer, dst), mixer_bytes);
            }
        }
#else
        exchange(core, get_read_ptr(14), dst, mixer_bytes);
#endif
    };
#endif
    const auto dt_dst = [](uint32_t b) {
#ifdef ADVANCE_DT
        return get_write_ptr(17) + (b % 2) * 8192;
#else
        return get_write_ptr(17);
#endif
    };
#ifdef PUSH_Y
    constexpr uint32_t pushed = PUSH_Y;
#else
    constexpr uint32_t pushed = 0;
#endif
    stamp(0);
    for (uint32_t b = 0; b < blocks; ++b) {
        const auto penultimate = [&](uint32_t index) {
#ifdef STAGE_TIMES
            if (b + 2 == blocks) {
                stamp(index);
            }
#endif
        };
        penultimate(11);
        stamp(1);
        if (core < 32 || helper) {
            cb_reserve_back(15, 48);
        }
#ifdef LOOKAHEAD_CONV
        const bool conv = (core >= 32 && core < 48) || channel < 32;
        constexpr uint32_t x_offset = scan_norm_offset;
#ifdef EARLY_DECAY
        if (conv) {
#else
        if (conv || (core < 32 && b > 0)) {
#endif
            cb_wait_front(14, 1);
        }
#else
        const bool conv = core < 48;
        constexpr uint32_t x_offset = 0;
        if (conv) {
            cb_wait_front(14, 1);
        }
#endif
#ifdef EARLY_GATE
        if (core < 32) {
            cb_reserve_back(38, 1);
        }
        if (channel < 32) {
            // The second barrier for the previous block witnessed
            // every CB20 result, including its final use of the gate.
            cb_wait_front(37, 1);
            noc_async_write(get_read_ptr(37), peer_addr(channel, get_write_ptr(38)), 4096);
        }
#endif
#ifdef EARLY_X
        const auto send_x = [&](uint32_t row) {
            // The channel worker's own CB15 stays at its base.
            const uint32_t dst = get_write_ptr(15) + ((row & 1) * 48 + channel) * mixer_bytes;
            noc_async_write(get_read_ptr(14), peer_addr(channel, dst), mixer_bytes);
        };
        if (channel < 32
#ifdef PIPE_SCAN
            && b == 0
#endif
        ) {
            send_x(b);
        }
#endif
#ifdef PUSH_SCAN_BC
        if (core >= 32 && core < 48 && (!advanced || b == 0)) {
            send_bc(b);
        }
#endif
        if (core < 48) {
#if defined(SPLIT_SCAN_NORM) && !defined(EARLY_DECAY)
            // CB14 on the state worker signals completion of the prior
            // scan. Drain each snapshot before consuming that state.
            if (core < 32 && b != 0) {
                snapshot(b - 1);
#ifdef LOOKAHEAD_CONV
                cb_pop_front(14, 1);
#endif
            }
#endif
#if defined(MAMBA_FUSED_POST) && defined(SPLIT_SCAN_NORM)
            if (core < 32 && b % 4 == 0) {
                cb_reserve_back(49, 4);
            }
#endif
        } else if (core == 48) {
            cb_wait_front(16, 2);
#ifdef PREFIX_BROADCAST
            // Every half-head consumes the same pair of dt/prefix tiles.
#ifdef ADVANCE_DT
            if (b == 0)
#endif
            {
                exchange(core, get_read_ptr(16), dt_dst(b), 8192);
            }
#endif
        }
        stamp(9);
#ifdef PIPE_SCAN
        // After startup the previous readout barrier also publishes
        // all of X, B, C and dt for this iteration.
        if (b == 0)
#endif
        {
            barrier(core);
        }
        stamp(2);
        penultimate(12);
#ifdef EARLY_BC
        // B, C and dt are fully replicated by this barrier. Let the
        // convolution and prefix producers run their next block now.
        if (core >= 32 && core < 48) {
            cb_pop_front(14, 1);
#ifdef ADVANCE_BC
            if (advanced && b + 1 < blocks) {
                // With shared decay, the readout and scaled B of b-1
                // were the final consumers of its CB15 half. The prior
                // readout barrier observed both, so it is safe to send
                // b+1 while the other half is in use by b.
                cb_wait_front(14, 1);
                send_bc(b + 1);
            }
#endif
        } else if (core == 48) {
            cb_pop_front(16, 2);
#ifdef ADVANCE_DT
            if (b + 1 < blocks) {
                cb_wait_front(16, 2);
                exchange(core, get_read_ptr(16), dt_dst(b + 1), 8192);
            }
#endif
        }
#endif
#ifdef EARLY_X
        if (channel < 32) {
            cb_pop_front(14, 1);
#ifdef PIPE_SCAN
            if (b + 1 < blocks) {
                cb_wait_front(14, 1);
                send_x(b + 1);
            }
#endif
        }
#endif
#ifdef EARLY_GATE
        if (core < 32) {
            cb_push_back(38, 1);
        }
        if (channel < 32) {
            cb_pop_front(37, 1);
        }
#endif
        penultimate(13);
        if (core < 32 || helper) {
            // The delayed pops at the next barrier keep remote producers
            // from overwriting these single-tile buffers on the next chunk.
#ifndef PREFIX_BROADCAST
            noc_async_read(peer_addr(48, get_read_ptr(16)), get_write_ptr(17), 8192);
#endif
#ifndef EARLY_X
            if (!helper) {
                noc_async_read(
                    peer_addr(core + x_offset, get_read_ptr(14)), get_write_ptr(15) + core * mixer_bytes, mixer_bytes);
            }
#endif
#ifndef PUSH_SCAN_BC
            for (uint32_t lane = 0; lane < 8; ++lane) {
#ifdef PREFIX_BROADCAST
                const uint32_t i = (lane + core) % 8;
#else
                const uint32_t i = lane;
#endif
                const uint32_t peer = 32 + (i / 4) * 8 + (core / 16) * 4 + i % 4;
                noc_async_read(peer_addr(peer, get_read_ptr(14)), get_write_ptr(15) + peer * mixer_bytes, mixer_bytes);
            }
#endif
#ifndef GATHER_PIPELINE
            noc_async_read_barrier();
            cb_push_back(15, 48);
#endif
            cb_reserve_back(18, 3);
            auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dt_dst(b));
            auto* dest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18));
            // Setting dt=0 and carrying forward the prefix makes every
            // padded row an identity step for the chunk-boundary state.
            const auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24));
#ifdef COUNTED_SCAN
            const uint32_t count = meta[6] == 1 ? meta[2] % 32 : meta[2];
#else
            const uint32_t count = meta[2];
#endif
            const uint32_t live = (b + 1 == blocks && count > 0 && count < 32) ? count : 32;
#ifdef GATHER_PIPELINE
            // The first barrier already completed the dt multicast.
            // Build the three vectors during remote B, C and X reads.
            if (live == 32) {
                for (uint32_t h = 0; h < 2; ++h) {
#pragma GCC unroll 4
                    for (uint32_t r = 0; r < 16; ++r) {
                        const uint32_t col = h * 512 + r * 16;
                        const uint32_t row = h * 256 + r;
                        const uint32_t step = src[col + head];
                        const uint32_t sum = src[1024 + col + head];
                        dest[col] = step;
#ifdef SCAN_DT_ROW
                        // Mirror dt into row zero of the same tile.
                        // Row and column zero agree at the origin.
                        dest[row] = step;
#endif
                        dest[1024 + col] = sum;
                        dest[2048 + row] = sum;
                    }
                }
            } else
#endif
            {
                uint32_t p = 0;
                for (uint32_t i = 0; i < 32; ++i) {
                    uint32_t col = (i / 16) * 512 + (i % 16) * 16;
                    uint32_t row = (i / 16) * 256 + i % 16;
                    if (i < live) {
                        dest[col] = src[col + head];
                        p = src[1024 + col + head];
                    } else {
                        dest[col] = 0;
                    }
#ifdef SCAN_DT_ROW
                    dest[row] = dest[col];
#endif
                    dest[1024 + col] = p;
                    dest[2048 + row] = p;
                }
            }
#ifdef GATHER_PIPELINE
            noc_async_read_barrier();
            cb_push_back(15, 48);
#endif
            cb_push_back(18, 3);
            stamp(3);
        }
#ifdef EARLY_DECAY
        if (core < 32 && b > 0) {
            // Launch the next shared W and scaled B while paired
            // updates are in flight. Reuse neither carry for a
            // snapshot until the prior FP32 state is complete.
            cb_wait_front(14, 1);
            snapshot(b - 1);
            cb_pop_front(14, 1);
        }
#endif
        if (channel < 32) {
#ifdef DEFER_SCAN_WRITE
            if (b > 0) {
                drain(b - 1);
            }
#endif
            cb_reserve_back(21, 32);
        }
#ifdef SHARE_SCAN_DECAY
        if (helper) {
#if SHARE_SCAN_DECAY == 2
            cb_wait_front(33, 1);
            const uint32_t w = get_read_ptr(33);
            for (uint32_t i = 0; i < 2; ++i) {
                noc_async_write(w, peer_addr(2 * head + i, w), mixer_bytes);
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < 2; ++i) {
                noc_semaphore_inc(peer_addr(2 * head + i, get_semaphore(2)), 1);
            }
            cb_pop_front(33, 1);
#endif
            cb_wait_front(26, 4);
            const uint32_t addr = get_read_ptr(26);
            for (uint32_t i = 0; i < 2; ++i) {
                noc_async_write(addr, peer_addr(2 * head + i, addr), 4 * mixer_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(26, 4);
        }
#endif
        if (core < 32) {
#ifdef SHARE_SCAN_DECAY
            // EARLY_DECAY and PIPE_SCAN alternate CB26 halves on
            // helpers and state workers. Otherwise the previous carry
            // retired before this iteration's startup barrier.
            cb_reserve_back(26, 4);
#if SHARE_SCAN_DECAY == 2
            cb_reserve_back(33, 1);
            auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            noc_semaphore_wait(done, 1);
            noc_semaphore_set(done, 0);
            cb_push_back(33, 1);
#endif
#endif
            cb_wait_front(20, 1);
            stamp(4);
#ifdef PUSH_Y
            // At the prior readout barrier all X workers had packed
            // X[b] after normalizing b-2. Reusing its half of CB21 is
            // now safe. Send a rotating subset to the matching group.
            const uint32_t dst = get_write_ptr(21) + ((b & 1) * 32 + core) * 2048;
            for (uint32_t i = 0; i < pushed; ++i) {
                const uint32_t channel = (core & 16) + ((core + 16 - i) & 15);
                noc_async_write(get_read_ptr(20), peer_addr(scan_norm_offset + channel, dst), 2048);
            }
#endif
        }
        stamp(10);
        penultimate(14);
        barrier(core);
        penultimate(15);
#ifdef SHARE_SCAN_DECAY
        if (core < 32) {
            cb_push_back(26, 4);
        }
#endif
        if (conv
#ifdef EARLY_X
            && channel >= 32
#endif
#ifdef EARLY_BC
            && (core < 32 || core >= 48)
#endif
        ) {
            cb_pop_front(14, 1);
        }
#ifndef EARLY_BC
        if (core == 48) {
            cb_pop_front(16, 2);
        }
#endif
        if (channel < 32) {
            for (uint32_t lane = pushed; lane < 16; ++lane) {
#ifdef PREFIX_BROADCAST
                const uint32_t peer = (channel & 16) + ((channel + lane) % 16);
#else
                const uint32_t peer = (channel & 16) + lane;
#endif
                uint32_t address = get_read_ptr(20);
#ifdef PIPE_SCAN
                address += (b % 2) * mixer_bytes;
#endif
                noc_async_read(peer_addr(peer, address), get_write_ptr(21) + peer * mixer_bytes, mixer_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(21, 32);
            penultimate(16);
            stamp(5);
#ifdef DEFER_SCAN_WRITE
            if (b + 1 == blocks) {
                drain(b);
            }
#else
            drain(b);
#endif
        }
#ifndef PREFIX_BROADCAST
        barrier(core);
#endif
        // Reuse requires all CB20 gathers to finish. PIPE_SCAN alternates
        // two tiles, so the following readout barrier protects this
        // generation. Other schedules synchronize before the next scan.
        if (core < 32) {
            cb_pop_front(20, 1);
            stamp(7);
        }
#ifdef MAMBA_FUSED_POST
        if (b % 4 == 3 || b + 1 == blocks) {
#ifdef SPLIT_SCAN_NORM
            barrier(core);
#endif
            if (core < 32) {
                cb_push_back(49, 4);
            }
            write_prompt_group(core, b / 4);
        }
#endif
    }
    if (core < 32) {
        cb_wait_front(11, 4);
        const auto* meta = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(24));
        const uint32_t slot = 1 + meta[0];
        const int32_t save = meta[4];
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t src = get_read_ptr(11) + i * 4096;
            noc_async_write_page((slot * 32 + core) * 4 + i, state, src);
            if (save > 0 && !saved) {
                noc_async_write_page((static_cast<uint32_t>(save) * 32 + core) * 4 + i, state, src);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(11, 4);
        stamp(8);
#ifndef MAMBA_FUSED_POST
        flush_stamps(core);
#endif
    }
#if defined(SPLIT_SCAN_NORM) && defined(STAGE_TIMES) && !defined(MAMBA_FUSED_POST)
    if (core >= 32) {
        stamp(8);
        flush_stamps(core);
    }
#endif
#ifdef COUNTED_SCAN
    cb_pop_front(24, 2);
#elif defined(LOOKAHEAD_CONV)
    if (core < 32 || helper) {
        cb_pop_front(24, 2);
    }
#endif
}
