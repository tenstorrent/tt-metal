// SPDX-License-Identifier: Apache-2.0
#include "prompt.hpp"
#include "../half_word.hpp"
#include "../markers.hpp"
#include "../projection/sync.hpp"

namespace {
void zeros(uint32_t p, uint32_t bytes) {
    for (uint32_t j = 0; j < bytes; j += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + j, MEM_ZEROS_SIZE);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr auto pa = TensorAccessorArgs<1>();
    constexpr auto ha = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto params = TensorAccessor(pa, get_arg_val<uint32_t>(0), 5984);
    const auto hist = TensorAccessor(ha, get_arg_val<uint32_t>(1), 4224);
    const auto projected = TensorAccessor(xa, get_arg_val<uint32_t>(2), 1568);
    const auto masks = TensorAccessor(ma, get_arg_val<uint32_t>(3), 2048);
    uint32_t head = get_arg_val<uint32_t>(4);
    uint32_t first = get_arg_val<uint32_t>(5);
    uint32_t rows = get_arg_val<uint32_t>(6);
    const auto meta = read_prompt<41, 7>(head, rows);
    const uint32_t slot = meta.slot;
    const bool fresh = meta.fresh;
    cb_reserve_back(23, 3);
    cb_reserve_back(24, 4);
    cb_reserve_back(29, 10);
    cb_reserve_back(30, 1);
    uint32_t p = get_write_ptr(23), sentinel = get_write_ptr(29);
    uint32_t t = get_write_ptr(24);
    noc_async_read(params.get_noc_addr(head), p, 5984);
    zeros(t, 8192);
    for (uint32_t i = 0; i < 10; ++i) {
        noc_async_read(masks.get_noc_addr(i), get_write_ptr(29) + i * 2048, 2048);
    }
    zeros(get_write_ptr(30), 2048);
    noc_async_read_barrier();
    cb_push_back(29, 10);
    auto scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(30));
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 8; ++j) {
            scale[128 * i + j] = 0x3f803f80;
        }
    }
    cb_push_back(30, 1);
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read(get_noc_addr(p + 1408 * i), t + 2048 * i, 1408);
    }
    auto gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 3 * 2048 + 708 * 2);
    for (uint32_t i = 0; i < 32; ++i) {
#ifdef NEMO_GDP_HALF
        gate[i] = 0x78007800;  // Two binary16 taps of 32768.
#else
        gate[i] = 0x3f803f80;
#endif
    }
    noc_async_read_barrier();
    cb_push_back(24, 4);
    auto w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p);
    // All three CBs hold one chunk and return to the same addresses.
    // Initialize unused rows before the upstream projection is ready.
    zeros(get_write_ptr(25), 11 * 2048);
    zeros(get_write_ptr(27), 8 * 4096);
    uint32_t ctl = get_write_ptr(28);
    zeros(ctl, 2048);
    for (uint32_t k = 1; k <= 2; ++k) {
        noc_async_read(get_noc_addr(sentinel), ctl + k * 2048, 2048);
    }
    zeros(ctl + 3 * 2048, 2 * 2048);
    noc_async_read_barrier();
#if defined(FUSED_PROJ) && !defined(NEMO_GDP_PANELS)
    await_input(9);
#endif
    Markers stamps;
    for (uint32_t start = first * 8; start < rows; start += groups * 8) {
#ifdef NEMO_HEAD_READY
        await_head(start / head_rows, head);
#elif defined(NEMO_GDP_PANELS)
        await_panel(9, 1 + start / 64);
#endif
        // Reader records the first seven slots. The writer records the
        // completion time in slot 7 and publishes after its final block.
        const uint32_t base = start == first * 8 ? 0 : start == (first + groups) * 8 ? 8 : 16;
        stamps.mark(base);
#ifdef NEMO_PACK_ROWS
        // Preserve global chunk numbering for peer selection, credit
        // slots, W1 placement and writeback of the final history rows.
        const auto local = segment_prompt<41>(head, start);
        const uint32_t row = start % NEMO_PACK_ROWS;
        const uint32_t left = local.count > row ? local.count - row : 0;
#else
        const uint32_t row = start;
        const uint32_t left = meta.count > start ? meta.count - start : 0;
#endif
        const uint32_t valid = left < 8 ? left : 8;
        cb_reserve_back(25, 11);
#ifndef NEMO_OVERLAP_PREPARE
        cb_reserve_back(27, 8);
#endif
        cb_reserve_back(28, 5);
        stamps.mark(base + 1);
        uint32_t raw = get_write_ptr(25), vec = get_write_ptr(27), control = get_write_ptr(28);
        if (start != first * 8 && valid < 8) {
            zeros(raw, 11 * 2048);
#ifndef NEMO_OVERLAP_PREPARE
            zeros(vec, 8 * 4096);
#endif
            noc_async_read_barrier();
        }
#ifdef NEMO_PACK_ROWS
        // The first three history rows may still contain another user's
        // data when CB25 wraps, including on a completely full chunk.
        if (!row && start && valid == 8) {
            zeros(raw, 3 * 2048);
        }
#endif
#ifdef NEMO_W1_EDGES
        // In each head the five internal stripes retain their row-major
        // positions. Crop only the two packetized edges, including in
        // the 1408-byte halo that can stop before the second edge.
        auto gather = [&](uint64_t base, uint32_t block, uint32_t skip, uint32_t width, uint32_t count, uint32_t out) {
            const uint32_t first = 256 - 32 * head;
            const uint32_t last = first + 5 * 256;
            auto read = [&](uint32_t src, uint32_t offset, uint32_t length, uint32_t stride) {
                noc_async_read_one_packet_set_state(base, length);
                const uint32_t p = static_cast<uint32_t>(base) + src + skip * stride;
                for (uint32_t i = 0; i < count; ++i) {
                    noc_async_read_one_packet_with_state(p + i * stride, out + offset + 2048 * i);
                }
            };
            read(edge_offset(block) + 32 * head, 0, first, 256);
            read(w1_offset(block) + first, first, (width < last ? width : last) - first, 1568);
            if (last < width) {
                read(edge_offset(block) + 2048, last, width - last, 256);
            }
        };
        if (row) {
            const uint32_t xy = get_arg_val<uint32_t>(13);
            gather(get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(56)), start / 8 - 1, 5, 1408, 3, raw);
        } else if (!fresh) {
            for (uint32_t i = 0; i < 3; ++i) {
                noc_async_read(hist.get_noc_addr(slot) + i * 1408, raw + i * 2048, 1408);
            }
        }
        gather(get_noc_addr(get_write_ptr(56)), start / 8, 0, 1568, valid, raw + 3 * 2048);
#elif defined(NEMO_W1_PACKETS)
        // In stripe-local coordinates, head h starts at byte 32*h.
        // Clip both ends to keep the original row and halo padding zero.
        auto gather = [&](uint64_t base, uint32_t width, uint32_t count, uint32_t out) {
            const uint32_t first_byte = 32 * head;
            for (uint32_t s = 0; s < 7; ++s) {
                if (256 * s >= first_byte + width) {
                    break;
                }
                const uint32_t begin = s ? 256 * s : first_byte;
                const uint32_t limit = 256 * (s + 1);
                const uint32_t end = first_byte + width < limit ? first_byte + width : limit;
                noc_async_read_one_packet_set_state(base, end - begin);
                const uint32_t src = static_cast<uint32_t>(base) + 2048 * s + begin % 256;
                const uint32_t dst = out + begin - first_byte;
                for (uint32_t i = 0; i < count; ++i) {
                    noc_async_read_one_packet_with_state(src + 256 * i, dst + 2048 * i);
                }
            }
        };
        if (row) {
            const uint32_t xy = get_arg_val<uint32_t>(13);
            const uint32_t src = get_write_ptr(56) + w1_offset(start / 8 - 1) + 5 * 256;
            gather(get_noc_addr(xy >> 16, xy & 65535, src), 1408, 3, raw);
        } else if (!fresh) {
            for (uint32_t i = 0; i < 3; ++i) {
                noc_async_read(hist.get_noc_addr(slot) + i * 1408, raw + i * 2048, 1408);
            }
        }
        gather(get_noc_addr(get_write_ptr(56) + w1_offset(start / 8)), 1568, valid, raw + 3 * 2048);
#else
        for (uint32_t i = 0; i < 3; ++i) {
            if (fresh && row == 0) {
                continue;
            }
#ifdef NEMO_DIRECT_W1
            const uint32_t xy = get_arg_val<uint32_t>(13);
            const auto addr =
                start
                    ? get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(56) + w1_offset(start / 8 - 1) + (5 + i) * 1568)
                    : hist.get_noc_addr(slot) + i * 1408;
#else
            auto addr = start ? projected.get_noc_addr((start - 3 + i) * 6 + head) : hist.get_noc_addr(slot) + i * 1408;
#endif
            noc_async_read(addr, raw + i * 2048, 1408);
        }
        for (uint32_t i = 0; i < valid; ++i) {
#ifdef NEMO_DIRECT_W1
            noc_async_read(
                get_noc_addr(get_write_ptr(56) + w1_offset(start / 8) + i * 1568), raw + (i + 3) * 2048, 1568);
#else
            noc_async_read(projected.get_noc_addr((start + i) * 6 + head), raw + (i + 3) * 2048, 1568);
#endif
        }
#endif
        noc_async_read_barrier();
#ifdef NEMO_DIRECT_W1
        // Only history extraction in scan_write needs this scratch.
        // Complete the last three live rows before releasing their chunks.
        // A checkpoint ends on a full eight-row chunk. Preserve its
        // final three rows too, coalescing overlapping halo writes.
#ifdef NEMO_PAGE_CARRY
        const bool checkpoint = start + 8 == checkpoint_rows(meta);
#else
        constexpr bool checkpoint = false;
#endif
        if (valid && (left < 11 || checkpoint)) {
            for (uint32_t i = checkpoint ? 5 : (left > 3 ? left - 3 : 0); i < valid; ++i) {
                noc_async_write(raw + (i + 3) * 2048, projected.get_noc_addr((start + i) * 6 + head), 1408);
            }
            noc_async_write_barrier();
        }
#endif
        cb_push_back(25, 11);
        stamps.mark(base + 2);
        // Each key row gets its own beta. The query's coefficient is sigmoid(80)=1.
        // dt occupies one slot per token, so a row times a lower-triangular mask
        // sums the decays between any two positions without cancellation.
        auto x = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw + 3 * 2048);
        auto c = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(control);
        uint16_t rate[8];
        for (uint32_t t = 0; t < 8; ++t) {
#ifdef NEMO_GDP_HALF
            rate[t] = t < valid ? half_control(x[t * 1024 + 707]) : gdp_unused_rate;
#else
            rate[t] = t < valid ? x[t * 1024 + 707] : gdp_unused_rate;
#endif
        }
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t row = r / 16 * 512 + r % 16 * 16;
            // Solve masks beta by the identity, so only its diagonal is used.
#ifdef NEMO_GDP_HALF
            c[row + r / 16 * 256 + r % 16] =
                r % 4 == 3 ? gdp_query_beta : half_control(x[(r / 4) * 1024 + 704 + r % 4]);
#else
            c[row + r / 16 * 256 + r % 16] = r % 4 == 3 ? gdp_query_beta : x[(r / 4) * 1024 + 704 + r % 4];
#endif
#ifdef NEMO_HALF_DECAY
            // The diagonal beta entries above still use all 32 rows.
            // Store one decay row for each time. The SFPU broadcasts it after exp.
            if (r >= 8) {
                continue;
            }
            constexpr uint32_t rows_per_time = 1;
#else
            constexpr uint32_t rows_per_time = 4;
#endif
            for (uint32_t t = 0; t < 8; ++t) {
                uint32_t at = row + t / 4 * 256 + t % 4 * 4;
                c[1024 + at] = t <= r / rows_per_time ? rate[t] : gdp_unused_rate;
#ifndef NEMO_REUSE_TAIL
                c[2048 + at] = rate[t];
#endif
            }
        }
        c[3072] = w[2880];
        c[4096] = w[2881];
        cb_push_back(28, 5);
        stamps.mark(base + 3);
#ifdef NEMO_OVERLAP_PREPARE
        // The preceding solve owns CB27 until the end of its affine
        // transform. Its raw inputs and controls were released earlier.
        cb_reserve_back(27, 8);
        if (start != first * 8 && valid < 8) {
            zeros(vec, 8 * 4096);
            noc_async_read_barrier();
        }
        noc_async_read_one_packet_set_state(get_noc_addr(get_read_ptr(26)), 64);
#else
        cb_wait_front(26, 8);
#endif
        uint32_t act = get_read_ptr(26);
        for (uint32_t n = 0; n < valid; ++n) {
#ifdef NEMO_OVERLAP_PREPARE
            cb_wait_front(26, n + 1);
#endif
#ifdef NEMO_PROFILE
            if (n == 0) {
                stamps.mark(base + 4);
            }
            if (n == 7) {
                stamps.mark(base + 5);
            }
#endif
#ifdef NEMO_QKV_SCATTER
            // The four rows for a token always share a face. Split the
            // contiguous Q, K, V and gate spans before the packet loop.
            const uint32_t src = act + n * 4096;
            const uint32_t dst = vec + n / 4 * 2048 + n % 4 * 256;
            auto pair = [&](uint32_t from, uint32_t tile, uint32_t row) {
                const uint32_t to = dst + tile * 4096 + row * 64;
                noc_async_read_one_packet_with_state(src + from, to);
                noc_async_read_one_packet_with_state(src + from + 64, to + 1024);
            };
            for (uint32_t h = 0; h < 4; ++h) {
#pragma GCC unroll 4
                for (uint32_t j = 0; j < 4; ++j) {
                    pair((4 * h + j) * 128, j, (h + 3) % 4);
                }
            }
            for (uint32_t h = 0; h < 3; ++h) {
                pair(2048 + h * 256, 4, h);
                pair(2176 + h * 256, 5, h);
            }
            pair(2832, 6, 3);
            pair(2960, 7, 3);
#else
            for (uint32_t i = 0; i < 48; ++i) {
                uint32_t row = n * 4 + (i < 32 ? ((i / 8 + 3) % 4) : i < 44 ? (i - 32) / 4 : 3);
                uint32_t tile = i < 32 ? (i % 8) / 2 : (i < 44 ? 4 : 6) + (i % 4) / 2;
                uint32_t dest = vec + tile * 4096 + (row / 16) * 2048 + (i % 2) * 1024 + (row % 16) * 64;
                const uint32_t src = act + n * 4096 + i * 64 + (i >= 44 ? 16 : 0);
#ifdef NEMO_OVERLAP_PREPARE
                noc_async_read_one_packet_with_state(src, dest);
#else
                noc_async_read(get_noc_addr(src), dest, 64);
#endif
            }
#endif
        }
        noc_async_read_barrier();
#ifdef NEMO_OVERLAP_PREPARE
        if (valid < 8) {
            cb_wait_front(26, 8);
        }
#endif
        cb_pop_front(26, 8);
        stamps.mark(base + 6);
        cb_push_back(27, 8);
    }
}
