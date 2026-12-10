// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm, NCHW path (Refinement 3): reader kernel. One source for every core (aten_group_norm_nchw.py).
//
// Runtime args: start, count (the core's run of x's flat tile order), rank (0: the core roots its first group
// segment; r >= 1: it is the r-th contributor to that group, whose root is root_x / root_y), num_remote, then
// num_remote (x, y) pairs: the later cores the core's last rooted group spills onto, in rank order. Common args: the
// addresses of x, weight, bias, mean, rstd, then stats_x / stats_y (core 0, where mean / rstd are assembled). The NoC
// this kernel reads on is the descriptor's (_core_nocs: NoC1 on odd grid columns, NoC0 elsewhere).
//
// Schedule:
//   1. issue the small reads (transaction id TRID_SMALL): the first face row of every group segment's first tile (its
//      pivot), and the face rows of weight / bias that hold the run's channels (one per change of channel / 16)
//   2. load the run, LOAD_BATCH tiles per batch, each tile on its own transaction id and handed to compute as soon as
//      it lands (Perf 1): its first held = min(prefix_tiles, count) tiles into cb_x (they stay for both passes), the
//      rest (streamed regime) through the ring cb_x_ring. Once the first batch is in flight and the small reads have
//      landed: publish the pivots (cb_pivots: p = mean of the face row's 16 elements, rounded to x's step, the same
//      bits on every core of the group) and the per-channel [w, b] table (cb_coefs) — both behind the x reads
//   3. combine: take each group segment's partials (cb_partials) as they come; a contributor writes its partial to
//      its root's gather slot and counts itself there (sem_gather); a root waits for its contributors, solves
//      (float32: e = S1 / L, var = max(S2 / L - e^2, 0), rstd = 1 / sqrt(var + eps), mean = p + e), writes
//      [p, e, rstd, mean] to each contributor (sem_result) and to core 0's inbox; a contributor waits for its root's
//   4. publish the per-group records [p, e, rstd, mean] (cb_segs) to compute; only then the stats records' write
//      barrier and their count on core 0 (sem_stats: off the critical path, Perf 1)
//   5. streamed: pass 2, the tiles past the prefix once more (through the ring) for normalize
//   6. core 0 (write_stats): once every group's record is in its inbox, assemble the (N, G) mean and rstd tiles
//      (zeros behind the last sample and group: the tile padding) and write them — on this RISC, idle by then, while
//      the writer stores (Perf 1: it was the writer's tail after its stores)
//
// Perf 1 (perf_experiments/combine_gap): the per-tile transaction ids let compute's moments keep pace with the reads
// (the last batch's moments no longer start after its last tile) and hide the pivot means and the [w, b] table behind
// the reads; the per-group records replace a per-channel copy after the combine; the solve's float32 multiplies and
// adds take an integer fast path (bit-identical). Measured in the op (device us, median of 3) on the cells whose
// combine is a large share of the run: (2, 320, 32, 32) 13.7 -> 11.6, (32, 64, 32, 32) 80.2 -> 70.0, (2, 1280, 32, 32)
// 28.8 -> 26.9, rank 5 (1, 64, 4, 32, 32) 10.3 -> 9.4; the large SDXL cells within noise.
// Never barrier on transaction id 0: untagged traffic counts there too (it hung core 0 in the bake-off).
//
// Raw dataflow by design: page streaming through a TensorAccessor, a few face-row reads, the cross-core gather /
// scatter of 16-byte records with semaphores, and a tile image built element by element (no kernel_lib helper
// describes these); the transaction ids through kernel_lib's set_read_trid / async_read_barrier_with_trid. The solve
// runs in software float32 on this RISC (no FPU; 1 / L a compile-time constant).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_partials = get_named_compile_time_arg_val("cb_partials");
constexpr uint32_t cb_pivots = get_named_compile_time_arg_val("cb_pivots");
constexpr uint32_t cb_coefs = get_named_compile_time_arg_val("cb_coefs");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t cb_segs = get_named_compile_time_arg_val("cb_segs");
constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
constexpr uint32_t cb_result = get_named_compile_time_arg_val("cb_result");
constexpr uint32_t cb_stats_inbox = get_named_compile_time_arg_val("cb_stats_inbox");
constexpr uint32_t cb_stats_tiles = get_named_compile_time_arg_val("cb_stats_tiles");
constexpr uint32_t sem_gather = get_named_compile_time_arg_val("sem_gather");
constexpr uint32_t sem_result = get_named_compile_time_arg_val("sem_result");
constexpr uint32_t sem_stats = get_named_compile_time_arg_val("sem_stats");
constexpr uint32_t plane_tiles = get_named_compile_time_arg_val("plane_tiles");
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr uint32_t channels = get_named_compile_time_arg_val("channels");
constexpr uint32_t num_groups = get_named_compile_time_arg_val("num_groups");
constexpr uint32_t n_samples = get_named_compile_time_arg_val("n_samples");
constexpr uint32_t group_elems = get_named_compile_time_arg_val("group_elems");
constexpr uint32_t cb_x_ring = get_named_compile_time_arg_val("cb_x_ring");
constexpr uint32_t prefix_tiles = get_named_compile_time_arg_val("prefix_tiles");
constexpr bool has_weight = get_named_compile_time_arg_val("has_weight") != 0;
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr bool write_stats = get_named_compile_time_arg_val("write_stats") != 0;
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t elem_bytes = get_named_compile_time_arg_val("elem_bytes");
constexpr uint32_t load_batch_tiles = get_named_compile_time_arg_val("load_batch_tiles");
constexpr uint32_t pivot_elems = get_named_compile_time_arg_val("pivot_elems");
constexpr uint32_t row_read_bytes = get_named_compile_time_arg_val("row_read_bytes");
constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");
constexpr uint32_t coef_words = get_named_compile_time_arg_val("coef_words");
constexpr uint32_t seg_words = get_named_compile_time_arg_val("seg_words");
constexpr uint32_t max_group_segments = get_named_compile_time_arg_val("max_group_segments");
constexpr uint32_t stat_tiles = get_named_compile_time_arg_val("stat_tiles");
// Perf ablation only (ABLATE in aten_group_norm_nchw.py; wrong output by design): skip the x tile reads, keep every
// reserve / barrier / push.
constexpr bool ablate_reads = (get_named_compile_time_arg_val("ablate") & 1) != 0;

// Transaction ids: x tile i of a batch on 1 + i, the small reads on TRID_SMALL (id 0 is never waited on).
constexpr uint32_t TRID_SMALL = 15;
static_assert(load_batch_tiles >= 1 && load_batch_tiles < TRID_SMALL, "x tiles take transaction ids 1..batch");

constexpr uint32_t group_channels = group_tiles / plane_tiles;
constexpr uint32_t FACE_ROW_ELEMS = 16;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FP32_TILE_BYTES = 4096;
constexpr uint32_t ONE_BITS = 0x3F800000u;
constexpr uint32_t INF_BITS = 0x7F800000u;
constexpr uint32_t NAN_BITS = 0x7FC00000u;
// Words of a group record (cb_segs, the gather / result slots, core 0's inbox): [pivot, e, rstd, mean].
constexpr uint32_t REC_PIVOT = 0;
constexpr uint32_t REC_E = 1;
constexpr uint32_t REC_RSTD = 2;
constexpr uint32_t REC_MEAN = 3;
// Words of a channel entry (cb_coefs): [w, b].
constexpr uint32_t COEF_W = 0;
constexpr uint32_t COEF_B = 1;
static_assert(slot_bytes == seg_words * sizeof(uint32_t), "a gathered record is one cb_segs entry");
static_assert(coef_words >= 2, "a channel entry holds [w, b]");

union FloatBits {
    uint32_t u;
    float f;
};
FORCE_INLINE float as_float(uint32_t u) {
    FloatBits b;
    b.u = u;
    return b.f;
}
FORCE_INLINE uint32_t as_bits(float f) {
    FloatBits b;
    b.f = f;
    return b.u;
}

// Element `index` of a face row at `addr` in x's dtype, as float32 bits.
FORCE_INLINE uint32_t element_bits(uint32_t addr, uint32_t index) {
    if constexpr (elem_bytes == 4) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr)[index];
    } else {
        return uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)[index]) << 16;
    }
}

// float32 bits rounded to x's step (bfloat16: nearest even), as float32 bits: x - p is then exact in fp32.
FORCE_INLINE uint32_t round_to_x_step(uint32_t bits) {
    if constexpr (elem_bytes == 4) {
        return bits;
    } else {
        return ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) << 16;
    }
}

// float32 multiply / add, IEEE round to nearest even, through an integer fast path when the operands and the result
// are normal; anything else (zero, subnormal, inf, NaN, over / underflow) takes the compiler's soft-float routine,
// so every result is bit-identical to `a * b` / `a + b` (Perf 1, perf_experiments/combine_gap: host-checked against
// the soft-float routines on 20 M random pairs and the special values). This RISC (rv32im) has no FPU: a libgcc
// __mulsf3 / __addsf3 is ~50-80 instructions plus a call, and the solve runs once per group, cold.
FORCE_INLINE float fmul(float a, float b) {
    const uint32_t ua = as_bits(a), ub = as_bits(b);
    const uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
    if (ea - 1u >= 254u || eb - 1u >= 254u) {
        return a * b;
    }
    const uint64_t prod = uint64_t((ua & 0x7FFFFFu) | 0x800000u) * uint64_t((ub & 0x7FFFFFu) | 0x800000u);
    const uint32_t top = uint32_t(prod >> 47);  // 1: prod in [2^47, 2^48)
    const uint32_t shift = 23u + top;
    int32_t e = int32_t(ea + eb) - 127 + int32_t(top);
    uint32_t m = uint32_t(prod >> shift);  // [2^23, 2^24)
    const uint32_t rem = uint32_t(prod) & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m & 1u))) {
        ++m;
        if (m == 0x1000000u) {
            m >>= 1;
            ++e;
        }
    }
    if (e <= 0 || e >= 255) {
        return a * b;
    }
    return as_float(((ua ^ ub) & 0x80000000u) | (uint32_t(e) << 23) | (m & 0x7FFFFFu));
}

FORCE_INLINE float fadd(float a, float b) {
    uint32_t ua = as_bits(a), ub = as_bits(b);
    if ((ua & 0x7FFFFFFFu) < (ub & 0x7FFFFFFFu)) {
        const uint32_t t = ua;
        ua = ub;
        ub = t;
    }
    const uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
    if (ea - 1u >= 254u || eb - 1u >= 254u) {
        return a + b;
    }
    const uint32_t ma = ((ua & 0x7FFFFFu) | 0x800000u) << 6;  // [2^29, 2^30)
    uint32_t mb = ((ub & 0x7FFFFFu) | 0x800000u) << 6;
    const uint32_t d = ea - eb;
    if (d >= 31u) {
        mb = 1u;  // sticky only
    } else if (d) {
        const uint32_t lost = mb & ((1u << d) - 1u);
        mb = (mb >> d) | (lost != 0u ? 1u : 0u);
    }
    int32_t e = int32_t(ea);
    uint32_t m;
    if (((ua ^ ub) >> 31) == 0u) {
        m = ma + mb;  // < 2^31
        if (m >= (1u << 30)) {
            m = (m >> 1) | (m & 1u);
            ++e;
        }
    } else {
        m = ma - mb;
        if (m == 0u) {
            return 0.0f;
        }
        const uint32_t lz = uint32_t(__builtin_clz(m)) - 2u;
        m <<= lz;
        e -= int32_t(lz);
    }
    uint32_t r = m >> 6;
    const uint32_t rem = m & 63u;
    if (rem > 32u || (rem == 32u && (r & 1u))) {
        ++r;
        if (r == 0x1000000u) {
            r >>= 1;
            ++e;
        }
    }
    if (e <= 0 || e >= 255) {
        return a + b;
    }
    return as_float((ua & 0x80000000u) | (uint32_t(e) << 23) | (r & 0x7FFFFFu));
}

FORCE_INLINE float fsub(float a, float b) { return fadd(a, as_float(as_bits(b) ^ 0x80000000u)); }

// a < 0 / a > 0 on the bits (the soft-float compare is a call too); NaN compares false.
FORCE_INLINE bool is_negative(float a) {
    const uint32_t u = as_bits(a);
    return (u >> 31) && (u & 0x7FFFFFFFu) != 0u && (u & 0x7FFFFFFFu) <= INF_BITS;
}
FORCE_INLINE bool is_positive(float a) {
    const uint32_t u = as_bits(a);
    return (u >> 31) == 0u && u != 0u && u <= INF_BITS;
}

// 1 / sqrt(a): NaN for a < 0 (or NaN), +inf for 0; two float32 Newton steps from the bit-trick estimate (its
// relative error <= 0.18 %; two steps take it under float32's rounding).
float rsqrt_of(float a) {
    if (!is_positive(a)) {
        return as_float((as_bits(a) & 0x7FFFFFFFu) == 0u ? INF_BITS : NAN_BITS);
    }
    float y = as_float(0x5F375A86u - (as_bits(a) >> 1));
    const float half_a = fmul(0.5f, a);
    for (uint32_t i = 0; i < 2; ++i) {
        y = fmul(y, fsub(1.5f, fmul(fmul(half_a, y), y)));
    }
    return y;
}

// The solve of one group from its sums into its record: [p, -, -, -] -> [p, e, rstd, mean].
FORCE_INLINE void solve_group(float s1, float s2, volatile tt_l1_ptr uint32_t* rec) {
    constexpr float inv_group_size = 1.0f / static_cast<float>(group_elems);
    const float e = fmul(s1, inv_group_size);
    float var = fsub(fmul(s2, inv_group_size), fmul(e, e));
    if (is_negative(var)) {
        var = 0.0f;
    }
    rec[REC_E] = as_bits(e);
    rec[REC_RSTD] = as_bits(rsqrt_of(fadd(var, as_float(eps_bits))));
    rec[REC_MEAN] = as_bits(fadd(as_float(rec[REC_PIVOT]), e));
}

// float32 bits -> bfloat16 bits, rounded to nearest even (a NaN stays a NaN): mean / rstd are rounded once.
FORCE_INLINE uint32_t float32_to_bfloat16_rne(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return (bits >> 16) | 0x0040u;
    }
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}

FORCE_INLINE void put_element(uint32_t tile_addr, uint32_t elem, uint32_t bits) {
    if constexpr (elem_bytes == 4) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr)[elem] = bits;
    } else {
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_addr)[elem] = float32_to_bfloat16_rne(bits);
    }
}
}  // namespace

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mean_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto rstd_args = TensorAccessorArgs<mean_args.next_compile_time_args_offset()>();
    namespace args = ::aten_group_norm::nchw;
    const uint32_t x_addr = get_common_arg_val<uint32_t>(args::reader_common::X_ADDR);
    [[maybe_unused]] const uint32_t w_addr = get_common_arg_val<uint32_t>(args::reader_common::WEIGHT_ADDR);
    [[maybe_unused]] const uint32_t b_addr = get_common_arg_val<uint32_t>(args::reader_common::BIAS_ADDR);
    [[maybe_unused]] const uint32_t mean_addr = get_common_arg_val<uint32_t>(args::reader_common::MEAN_ADDR);
    [[maybe_unused]] const uint32_t rstd_addr = get_common_arg_val<uint32_t>(args::reader_common::RSTD_ADDR);
    [[maybe_unused]] const uint32_t stats_x = get_common_arg_val<uint32_t>(args::reader_common::STATS_X);
    [[maybe_unused]] const uint32_t stats_y = get_common_arg_val<uint32_t>(args::reader_common::STATS_Y);

    const uint32_t start = get_arg_val<uint32_t>(args::reader_rt::START);
    const uint32_t count = get_arg_val<uint32_t>(args::reader_rt::COUNT_TILES);
    const uint32_t rank = get_arg_val<uint32_t>(args::reader_rt::RANK);
    const uint32_t root_x = get_arg_val<uint32_t>(args::reader_rt::ROOT_X);
    const uint32_t root_y = get_arg_val<uint32_t>(args::reader_rt::ROOT_Y);
    const uint32_t num_remote = get_arg_val<uint32_t>(args::reader_rt::NUM_REMOTE);
    constexpr uint32_t REMOTE_ARGS = args::reader_rt::REMOTE_BASE;

    const uint32_t end = start + count;
    const uint32_t g_first = start / group_tiles;
    const uint32_t num_group_segments = (end - 1) / group_tiles - g_first + 1;
    const uint32_t ch_first = start / plane_tiles;
    const uint32_t num_channel_segments = (end - 1) / plane_tiles - ch_first + 1;

    Noc noc;
    const auto x_accessor = TensorAccessor(x_args, x_addr);
    [[maybe_unused]] const auto w_accessor = TensorAccessor(w_args, w_addr);
    [[maybe_unused]] const auto b_accessor = TensorAccessor(b_args, b_addr);

    // Scratch regions (the same L1 address on every core). cb_segs holds this core's group records; it is pushed to
    // compute once they are final (step 4).
    const uint32_t stage_base = CircularBuffer(cb_stage).get_write_ptr();
    const uint32_t wb_base = stage_base + max_group_segments * row_read_bytes;  // [weight row][bias row] per read
    const uint32_t segs_base = CircularBuffer(cb_segs).get_write_ptr();
    const uint32_t gather_base = CircularBuffer(cb_gather).get_write_ptr();
    const uint32_t result_base = CircularBuffer(cb_result).get_write_ptr();
    auto seg = [&](uint32_t k) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(segs_base + k * slot_bytes); };
    CircularBuffer segs(cb_segs);
    segs.reserve_back(1);  // filled in place below, pushed in step 4

    // ---------------- 1. small reads: pivot rows, weight / bias rows ----------------
    dataflow_kernel_lib::set_read_trid(noc, TRID_SMALL);
    for (uint32_t k = 0; k < num_group_segments; ++k) {
        noc_async_read(
            x_accessor.get_noc_addr((g_first + k) * group_tiles), stage_base + k * row_read_bytes, row_read_bytes);
    }
    // The face row of channel c: row 0 of face (c % 32) / 16 of tile c / 32 of the (C,) TILE tensor.
    auto face_row_offset = [](uint32_t c) { return ((c % TILE_DIM) / FACE_ROW_ELEMS) * FACE_ELEMS * elem_bytes; };
    if constexpr (has_weight || has_bias) {
        uint32_t reads = 0;
        uint32_t last_row = 0xFFFFFFFFu;
        for (uint32_t j = 0; j < num_channel_segments; ++j) {
            const uint32_t c = (ch_first + j) % channels;
            if (c / FACE_ROW_ELEMS == last_row) {
                continue;
            }
            last_row = c / FACE_ROW_ELEMS;
            const uint32_t dst = wb_base + reads * 2 * row_read_bytes;
            if constexpr (has_weight) {
                noc_async_read(w_accessor.get_noc_addr(c / TILE_DIM, face_row_offset(c)), dst, row_read_bytes);
            }
            if constexpr (has_bias) {
                noc_async_read(
                    b_accessor.get_noc_addr(c / TILE_DIM, face_row_offset(c)), dst + row_read_bytes, row_read_bytes);
            }
            ++reads;
        }
    }

    // ---------------- once the small reads land: pivots and the [w, b] table ----------------
    auto publish_pivots = [&]() {
        CircularBuffer pivots(cb_pivots);
        pivots.reserve_back(1);
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pivots.get_write_ptr());
        for (uint32_t k = 0; k < num_group_segments; ++k) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < pivot_elems; ++i) {
                sum = fadd(sum, as_float(element_bits(stage_base + k * row_read_bytes, i)));
            }
            const uint32_t p = round_to_x_step(as_bits(fmul(sum, 1.0f / pivot_elems)));
            out[k] = p;
            seg(k)[REC_PIVOT] = p;
        }
        pivots.push_back(1);
    };
    auto publish_wb = [&]() {
        MaybeDeviceZoneScope("rd_coefs_wb");
        CircularBuffer coefs(cb_coefs);
        coefs.reserve_back(1);
        auto* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefs.get_write_ptr());
        uint32_t reads = 0;
        uint32_t last_row = 0xFFFFFFFFu;
        for (uint32_t j = 0; j < num_channel_segments; ++j) {
            const uint32_t c = (ch_first + j) % channels;
            if (c / FACE_ROW_ELEMS != last_row) {
                last_row = c / FACE_ROW_ELEMS;
                ++reads;
            }
            const uint32_t row = wb_base + (reads - 1) * 2 * row_read_bytes;
            auto* entry = table + j * coef_words;
            entry[COEF_W] = has_weight ? element_bits(row, c % FACE_ROW_ELEMS) : ONE_BITS;
            entry[COEF_B] = has_bias ? element_bits(row + row_read_bytes, c % FACE_ROW_ELEMS) : 0u;
        }
        coefs.push_back(1);
    };

    // ---------------- 2. the run ----------------
    const uint32_t held = count < prefix_tiles ? count : prefix_tiles;  // run tiles resident in cb_x
    const uint32_t tile_bytes = CircularBuffer(cb_x).get_tile_size();
    bool small_pending = true;
    // Run tiles [first, last) into `cb`: a batch's tiles are issued on transaction ids 1..batch and pushed one at a
    // time as each lands. Pages are pushed one at a time so that the write pointer wraps exactly at a ring's end (a
    // streamed pass may leave it anywhere); a batch's reads wrap by hand.
    auto load = [&](uint32_t cb, uint32_t first, uint32_t last) {
        CircularBuffer tiles(cb);
        const uint32_t ring_limit = get_local_cb_interface(cb).fifo_limit;
        const uint32_t ring_bytes = get_local_cb_interface(cb).fifo_size;
        for (uint32_t done = first; done < last; done += load_batch_tiles) {
            const uint32_t batch = last - done < load_batch_tiles ? last - done : load_batch_tiles;
            tiles.reserve_back(batch);
            uint32_t dst = tiles.get_write_ptr();
            for (uint32_t i = 0; i < batch; ++i) {
                if (dst >= ring_limit) {
                    dst -= ring_bytes;
                }
                dataflow_kernel_lib::set_read_trid(noc, 1 + i);
                if constexpr (!ablate_reads) {
                    noc_async_read(x_accessor.get_noc_addr(start + done + i), dst, tile_bytes);
                }
                dst += tile_bytes;
            }
            if (small_pending) {
                // The first batch is in flight: the pivots and the [w, b] table are computed behind it.
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, TRID_SMALL);
                publish_pivots();
                publish_wb();
                small_pending = false;
            }
            for (uint32_t i = 0; i < batch; ++i) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, 1 + i);
                tiles.push_back(1);
            }
        }
    };
    {
        MaybeDeviceZoneScope("rd_load");
        load(cb_x, 0, held);
        load(cb_x_ring, held, count);
    }

    // ---------------- 3. combine ----------------
    CircularBuffer partials(cb_partials);
    {
        MaybeDeviceZoneScope("rd_partials");
        for (uint32_t k = 0; k < num_group_segments; ++k) {
            partials.wait_front(2);
            const uint32_t base = partials.get_read_ptr();
            seg(k)[REC_E] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base)[0];  // S1 until solved
            seg(k)[REC_RSTD] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + FP32_TILE_BYTES)[0];  // S2
            partials.pop_front(2);
            if (k == 0 && rank > 0) {
                // [p, S1, S2, -] -> slot rank - 1 of the root's gather.
                noc_async_write(
                    segs_base, get_noc_addr(root_x, root_y, gather_base + (rank - 1) * slot_bytes), slot_bytes);
                noc_async_write_barrier();
                Semaphore<> arrived(sem_gather);
                arrived.up(noc, root_x, root_y, 1);  // completion: the kernel's closing full barrier
            }
        }
    }

    const uint32_t rooted_first = rank > 0 ? 1 : 0;  // this core's first rooted group segment
    {
        MaybeDeviceZoneScope("rd_solve");
        for (uint32_t k = rooted_first; k < num_group_segments; ++k) {
            float s1 = as_float(seg(k)[REC_E]);
            float s2 = as_float(seg(k)[REC_RSTD]);
            const bool spills = k + 1 == num_group_segments && num_remote > 0;
            if (spills) {
                Semaphore<> arrived(sem_gather);
                arrived.wait_min(num_remote);
                for (uint32_t r = 0; r < num_remote; ++r) {
                    auto* slot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_base + r * slot_bytes);
                    s1 = fadd(s1, as_float(slot[REC_E]));
                    s2 = fadd(s2, as_float(slot[REC_RSTD]));
                }
            }
            solve_group(s1, s2, seg(k));
            const uint32_t record = segs_base + k * slot_bytes;
            if (spills) {
                for (uint32_t r = 0; r < num_remote; ++r) {
                    const uint32_t x = get_arg_val<uint32_t>(REMOTE_ARGS + 2 * r);
                    const uint32_t y = get_arg_val<uint32_t>(REMOTE_ARGS + 2 * r + 1);
                    noc_async_write(record, get_noc_addr(x, y, result_base), slot_bytes);
                }
            }
            if constexpr (write_stats) {
                // The record to core 0's inbox; its barrier and count wait until compute has its records (step 4).
                const uint32_t inbox = CircularBuffer(cb_stats_inbox).get_write_ptr();
                noc_async_write(record, get_noc_addr(stats_x, stats_y, inbox + (g_first + k) * slot_bytes), slot_bytes);
            }
            if (spills) {
                noc_async_write_barrier();
                Semaphore<> result(sem_result);
                for (uint32_t r = 0; r < num_remote; ++r) {
                    result.up(
                        noc,
                        get_arg_val<uint32_t>(REMOTE_ARGS + 2 * r),
                        get_arg_val<uint32_t>(REMOTE_ARGS + 2 * r + 1),
                        1);
                }
            }
        }
    }
    if (rank > 0) {
        MaybeDeviceZoneScope("rd_result_wait");
        Semaphore<> result(sem_result);
        result.wait_min(1);
        auto* from_root = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_base);
        seg(0)[REC_E] = from_root[REC_E];
        seg(0)[REC_RSTD] = from_root[REC_RSTD];
        seg(0)[REC_MEAN] = from_root[REC_MEAN];
    }

    // ---------------- 4. compute's statistics: the group records themselves ----------------
    {
        MaybeDeviceZoneScope("rd_coefs");
        segs.push_back(1);
    }
    if constexpr (write_stats) {
        if (rooted_first < num_group_segments) {
            noc_async_write_barrier();
            Semaphore<> stats(sem_stats);
            stats.up(noc, stats_x, stats_y, num_group_segments - rooted_first);
        }
    }

    // ---------------- 5. streamed: the run again, for normalize ----------------
    {
        MaybeDeviceZoneScope("rd_pass2");
        load(cb_x_ring, held, count);
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // untagged again

    // ---------------- 6. core 0: the mean / rstd tiles ----------------
    if constexpr (write_stats) {
        if (start == 0) {
            MaybeDeviceZoneScope("rd_stats");
            const auto mean_accessor = TensorAccessor(mean_args, mean_addr);
            const auto rstd_accessor = TensorAccessor(rstd_args, rstd_addr);
            constexpr uint32_t group_cols_tiles = (num_groups + TILE_DIM - 1) / TILE_DIM;
            const uint32_t stat_tile_bytes = CircularBuffer(cb_stats_tiles).get_tile_size();
            CircularBuffer images(cb_stats_tiles);  // never pushed: [mean tiles][rstd tiles]
            const uint32_t image_base = images.get_write_ptr();
            noc.async_write_zeros(images, 2 * stat_tiles * stat_tile_bytes);
            noc.write_zeros_l1_barrier();
            Semaphore<> arrived(sem_stats);
            arrived.wait_min(n_samples * num_groups);
            auto* inbox =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_stats_inbox).get_write_ptr());
            for (uint32_t gg = 0; gg < n_samples * num_groups; ++gg) {
                const uint32_t n = gg / num_groups;
                const uint32_t g = gg % num_groups;
                const uint32_t tile = (n / TILE_DIM) * group_cols_tiles + g / TILE_DIM;
                const uint32_t r = n % TILE_DIM;
                const uint32_t c = g % TILE_DIM;
                const uint32_t elem =
                    ((r / FACE_DIM) * 2 + c / FACE_DIM) * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM + c % FACE_DIM;
                put_element(image_base + tile * stat_tile_bytes, elem, inbox[gg * seg_words + REC_MEAN]);
                put_element(image_base + (stat_tiles + tile) * stat_tile_bytes, elem, inbox[gg * seg_words + REC_RSTD]);
            }
            for (uint32_t t = 0; t < stat_tiles; ++t) {
                noc_async_write(image_base + t * stat_tile_bytes, mean_accessor.get_noc_addr(t), stat_tile_bytes);
                noc_async_write(
                    image_base + (stat_tiles + t) * stat_tile_bytes, rstd_accessor.get_noc_addr(t), stat_tile_bytes);
            }
            noc_async_write_barrier();
        }
    }
    noc.async_full_barrier();
}
