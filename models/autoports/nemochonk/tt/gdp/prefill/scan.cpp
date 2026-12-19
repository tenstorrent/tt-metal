// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"

namespace {
constexpr uint32_t input = 20, payload = 21, initial = 22, original = 23, state = 24, exact = 25, final_state = 26;
constexpr uint32_t gamma_w = 27, corrections = 28, square = 29, scaler = 30, statistic = 31, output = 32, gated = 33;

ALWI void record(uint32_t source, uint32_t count) {
    tile_regs_acquire();
    reconfig_data_format_srca(source);
    copy_init(source);
    for (uint32_t i = 0; i < count; ++i) {
        copy_tile(source, i, i);
    }
    emit(35, count);
}

// U = P + W S, query values have the opposite sign of the readout.
ALWI void read_state(uint32_t prev) {
    cb_wait_front(prev, 8);
#if NEMO_REMOTE_GATE == 2 || defined(NEMO_LOCAL_QUERY_GATE)
    cb_reserve_back(45, 2);
#endif
    cb_reserve_back(corrections, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(payload);
    copy_init(payload);
    copy_tile(payload, 8, 0);
    copy_tile(payload, 9, 1);
    reconfig_data_format<SrcOrder::Reverse>(input, prev);
    matmul_init(input, prev);
    for (uint32_t k = 0; k < 4; ++k) {
        for (uint32_t v = 0; v < 2; ++v) {
            matmul_tiles(input, prev, k, 2 * k + v, v);
        }
    }
    emit<true>(corrections, 2);
    cb_push_back(corrections, 2);
#if NEMO_REMOTE_GATE == 2 || defined(NEMO_LOCAL_QUERY_GATE)
    cb_push_back(45, 2);
#endif
#ifdef NEMO_PACK_ROWS
    if (prev != initial)
#endif
    {
        cb_pop_front(prev, 8);
    }
    cb_wait_front(corrections, 2);
}

// Carry S in fp32 between chunks. Decay and accumulation target full DST.
ALWI void update_state(uint32_t prev, bool last, [[maybe_unused]] bool snapshot = false) {
    cb_wait_front(prev, 8);
    uint32_t dest = last ? final_state : state;
    cb_reserve_back(dest, 8);
#ifdef NEMO_PAGE_CARRY
    if (snapshot) {
        cb_reserve_back(final_state, 8);
    }
#endif
    if (!last) {
        cb_reserve_back(exact, 8);
    }
#ifdef NEMO_GROUPED_STATE
    // Two adjacent 32x64 K stripes share the same decay. Full sync
    // exposes eight FP32 slots, of which the first five are live here.
    constexpr uint32_t count = 4;
#else
    constexpr uint32_t count = 2;
#endif
    for (uint32_t start = 0; start < 8; start += count) {
        tile_regs_acquire();
        reconfig_data_format_srca(prev);
        copy_init(prev);
        for (uint32_t t = 0; t < count; ++t) {
            copy_tile(prev, start + t, t);
        }
        copy_tile(payload, 12, count);
        mul_binary_tile_init();
        for (uint32_t t = 0; t < count; ++t) {
            mul_binary_tile(t, count, t);
        }
        reconfig_data_format<SrcOrder::Reverse>(input, corrections);
        matmul_init(input, corrections);
        for (uint32_t t = 0; t < count; ++t) {
            matmul_tiles(input, corrections, (start + t) / 2 + 4, t % 2, t);
        }
#ifdef NEMO_PAGE_CARRY
        // The normal FP32 carry ring and the terminal page CB have
        // identical formats. Reuse DST before releasing its half.
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(dest);
        for (uint32_t t = 0; t < count; ++t) {
            pack_tile(t, dest);
        }
        if (snapshot) {
            for (uint32_t t = 0; t < count; ++t) {
                pack_tile(t, final_state);
            }
        }
        tile_regs_release();
#else
        emit(dest, count);
#endif
    }
#ifdef NEMO_PACK_ROWS
    if (prev != original)
#endif
    {
        cb_pop_front(prev, 8);
    }
    cb_push_back(dest, 8);
#ifdef NEMO_PAGE_CARRY
    if (snapshot) {
        cb_push_back(final_state, 8);
    }
#endif
    if (!last) {
        cb_push_back(exact, 8);
    }
}

template <uint32_t corr, uint32_t gate, uint32_t offset>
ALWI void multiply_gate() {
    cb_reserve_back(gated, 2);
    tile_regs_acquire();
    reconfig_data_format(corr, gate);
    mul_init(corr, gate);
    for (uint32_t i = 0; i < 2; ++i) {
        mul_tiles(corr, gate, i, i + offset, i);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0xbdb504f3);
    mul_unary_tile(1, 0xbdb504f3);
    emit<true>(gated, 2);
    cb_push_back(gated, 2);
}

template <uint32_t source, uint32_t dest>
ALWI void normalize_gate(bool dump, uint32_t gamma_offset) {
    cb_wait_front(source, 2);
    inverse_norm<true, square, statistic, scaler>(source, 0);
    if (dump) {
        record(source, 2);
        record(statistic, 1);
        record(gamma_w, 2);
        cb_push_back(35, 7);
    }
    cb_reserve_back(dest, 2);
    tile_regs_acquire();
    reconfig_data_format(source, statistic);
    mul_bcast_cols_init(source, statistic);
    for (uint32_t i = 0; i < 2; ++i) {
        mul_tiles_bcast_cols(source, statistic, i, 0, i);
    }
    reconfig_data_format_srca(gamma_w);
    copy_init(gamma_w);
    copy_tile(gamma_w, gamma_offset, 2);
    copy_tile(gamma_w, gamma_offset + 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 3, 1);
#ifdef NEMO_GDP_WIDE_GATE
    static_assert(dest == 52);
    emit<false, true>(dest, 2);
#else
    emit(dest, 2);
#endif
    cb_push_back(dest, 2);
    cb_pop_front(source, 2);
    cb_pop_front(statistic, 1);
}

ALWI void gate_output(bool dump, bool flush) {
    if (dump) {
        cb_reserve_back(35, 7);
        record(corrections, 2);
    }
#if NEMO_REMOTE_GATE != 2 && !defined(NEMO_LOCAL_QUERY_GATE)
    multiply_gate<corrections, input, 10>();
#endif
    cb_pop_front(corrections, 2);
    cb_pop_front(input, 13);
    cb_pop_front(payload, 13);
#ifndef NEMO_REMOTE_GATE
#ifdef NEMO_BATCH_GATE
    if (!flush) {
        return;
    }
#ifdef NEMO_LOCAL_QUERY_GATE
    // The writer has compacted four sets of query rows from the FP32
    // correction and gate operands. Multiply and scale only those rows.
    cb_wait_front(43, 4);
    multiply_gate<43, 43, 2>();
    cb_pop_front(43, 4);
    normalize_gate<gated, 52>(dump, 0);
#else
    normalize_gate<43, 52>(dump, 0);
#endif
#else
    normalize_gate<gated, output>(dump, 0);
#endif
#endif
}
}  // namespace

#ifdef NEMO_GATE_WORKER
void kernel_main() {
    // The scanner's four 8-token readouts occupy consecutive rows here.
    // Multiplication and scaling are elementwise before the rowwise RMS.
    compute_kernel_hw_startup(43, 43, output);
    cb_wait_front(scaler, 1);
    cb_wait_front(gamma_w, 6);
    const auto pages = get_arg_val<uint32_t>(2);
    for (uint32_t page = 0; page < pages; ++page) {
        for (uint32_t h = 0; h < 3; ++h) {
#if NEMO_REMOTE_GATE == 2
            cb_wait_front(43, 4);
            multiply_gate<43, 43, 2>();
            cb_pop_front(43, 4);
            normalize_gate<gated, output>(false, h * 2);
#else
            normalize_gate<43, output>(false, h * 2);
#endif
        }
    }
    cb_pop_front(scaler, 1);
    cb_pop_front(gamma_w, 6);
}
#else
void kernel_main() {
    compute_kernel_hw_startup(input, initial, corrections);
    uint32_t chunks = get_arg_val<uint32_t>(0);
    [[maybe_unused]] uint32_t checkpoint = 0;
#ifdef NEMO_PAGE_CARRY
    PACK(checkpoint = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#endif
    cb_wait_front(scaler, 1);
    cb_wait_front(gamma_w, 2);
    for (uint32_t i = 0; i < chunks; ++i) {
        cb_wait_front(input, 13);
        cb_wait_front(payload, 13);
#ifdef NEMO_PACK_ROWS
        constexpr uint32_t segment = NEMO_PACK_ROWS / 8;
        const uint32_t local = i % segment;
        // The two initial descriptors alias a single read-only zero
        // state. The intermediate and final descriptors are disjoint.
        read_state(local ? state : initial);
        update_state(local ? exact : original, local + 1 == segment);
#else
        read_state(i ? state : initial);
        update_state(i ? exact : original, i + 1 == chunks, i + 1 == checkpoint);
#endif
        gate_output(i == 0 && get_arg_val<uint32_t>(1), (i + 1) % 4 == 0 || i + 1 == chunks);
    }
#ifdef NEMO_PACK_ROWS
    cb_pop_front(initial, 8);
    cb_pop_front(original, 8);
#endif
    cb_pop_front(scaler, 1);
#ifdef NEMO_GDP_WIDE_GATE
    // The final normalized readout also uses ten fraction bits.
    pack_reconfig_data_format(52);
#elif defined(NEMO_GDP_PACK_ROUND) && NEMO_REMOTE_GATE == 1
    // Only this scanner ends on an intermediate, the gated readout.
    // Drain it before restoring the normal FP32 packer for the next program.
    pack_reconfig_data_format(gated);
#endif
    cb_pop_front(gamma_w, 2);
}
#endif
