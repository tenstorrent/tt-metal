// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_norm reader (NCRISC; NoC0, NoC1 on the DRAM odd-column cores: the program factory's "NoC pairing").
//
// Once per kernel, after block 0's last pass-1 push: group map and the affine map ring zeroed by NoC writes (one
// tile from MEM_ZEROS, then whole-tile self-copies of it), then the map's one-hot halfword stores. On unit roots,
// MEM_ZEROS writes over dfb::group_shift at the first pilot step (only its row 0 is rewritten per block).
// GN_MAP_ALIASED (sharded): the group map is the start of the affine map ring, so the affine maps are built only after
// compute pops the map (its one collapse) and the map's ones are zeroed again.
// Per block (one unit = image n, channel slice s, rows [row_start, row_start + rows_core)):
//   pilot : image row PILOT_ROW (interleaved; sharded: row 0) of the slice -> staging -> dfb::pilot_rows (row 0:
//           -k, k the shift of each lane's group = the median of the group's first, middle and last channel in
//           that row; pass 1 accumulates x + (-k)) and, on the unit root,
//           dfb::group_shift (lane g = +k of group g, row 0 only, pushed at once); read together with chunk 0, built
//           after a pass-1 credit push
//   pass 1: chunks 0..B-1 -> the input ring (TILE: both views, lockstep) or dfb::input_rm sticks (RM);
//           compute keeps the last K chunks on the keep view
//   affine: gamma / beta slices -> staging (read issued after the last pass-1 push, ahead of the map build) -> the
//           expand matmul's gamma map (gamma[c] at row g(c), column c's lane) + beta map (row 0 = -beta[c]),
//           dfb::gamma_rows (stall shadow of the combine)
//   pass 2: re-read chunks 0..B-K-1 -> the input ring (dfb::input_rm for RM)
//   output share (DRAM interleaved): compute packs each pass-2 chunk for whichever DM RISC has a free output slot
//           (the writer's dfb::output_tiles preferred, else this RISC's dfb::output_b) and names the chunk's pass-2
//           index q on that consumer's sequence CB (dfb::out_seq_b here; END closes the block). This RISC writes its
//           share to DRAM on its own NoC: it drains dfb::output_b while a pass-2 re-read waits for ring room, then
//           to END after the block's last re-read. Both NoCs carry pass-2 writes, in proportion to how fast each
//           drains (a pass-2 writer on NOC0 is ~6x slower per chunk than on NOC1 in DRAM-congested units).
// Every chunk pushes the nominal T pages (ragged tail: only rows_valid tile-rows transferred).
// SHARDED: the input CB (TILE: the ring, RM: dfb::input_rm) is backed on this core's own shard, so a chunk is
// a credit push with no data movement; the pilot comes from the unit root's shard (row 0 of the image).
//
// A slice lane v (0 .. W*32) holds channel s*P + (v mod P), P = MAP_PERIOD: P = W*32 except a sharded RM
// slice narrower than a tile multiple, which compute tilizes as k = W*32/P sticks per tile row.
// C % 32 != 0 (interleaved): the last slice holds only VC_LAST channels in ceil(VC_LAST / 32) tiles;
// pilot, stick, tile and affine reads and the output writes cover just those (RM: the stick's last vc * elem bytes).
//
// Formats: the input is bf16 or Float32 (IN_TILE_BYTES; a sharded Float32 input always has SFPU_SHIFT), gamma /
// beta bf16 or Float32 (AFF_ELEM), ROW_MAJOR or TILE (AFF_TILE: row 0 of each (1, C) tile carries the values, read
// as one 64 B row-0 run of faces 0 / 1 per channel tile). The pilot k is bf16, except for a Float32 input with
// compute's SFPU shift (SFPU_SHIFT): there it is the full Float32 sample, and the pilot rows are Float32 with -k on
// rows 0..3. The group map and -1 tile stay bf16; the affine maps take gamma /
// beta's format (dfb::gamma_rows page = AMAP_TILE_BYTES).
//
// Raw stores: map / affine-map one-hot stores and pilot row-0 copies have no helper
// (generate_index_tile writes a ramp, fill_tile_column writes all 32 rows); DRAM reads are TensorAccessor.
// The prologue's zero fills are stateful NoC *writes* from MEM_ZEROS (not Noc::async_write_zeros, whose loopback
// reads share the read barrier with the in-flight gamma / beta DRAM read), and the affine maps are 8-word
// load-then-store runs (no helper copies a strided L1 word run).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ckernel.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "vendor/gn_perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/groupnorm_args.hpp"

namespace {
namespace gn_args = ::groupnorm_kernel_args;
constexpr uint32_t OUT_SEQ_END = gn_args::OUT_SEQ_END;

// The byte layout the planner sizes the CBs and the staging by (args header).
constexpr uint32_t BF16_TILE_BYTES = gn_args::BF16_TILE_BYTES;  // the group map (always bf16)
constexpr uint32_t F32_TILE_BYTES = gn_args::F32_TILE_BYTES;
constexpr uint32_t BF16_ONE = 0x3F80;
// ROW_MAJOR affine read alignment.
constexpr uint32_t ALIGN = gn_args::AFFINE_READ_ALIGN;
// TILE pilot / gamma: one read of a face's row 0 (bf16: rows 0-1).
constexpr uint32_t ROW0_READ_BYTES = gn_args::ROW0_READ_BYTES;
// Group lanes in one tile row.
constexpr uint32_t MAX_LANES = gn_args::MAX_GROUP_LANES;
// Sharded TILE pilot: one read per group lane.
constexpr uint32_t PILOT_SLOT_BYTES = gn_args::PILOT_SLOT_BYTES;
// bfloat8_b tile: a 64 B exponent section - one shared exponent byte per 16-lane face row, face-major
// (face f row r at f * 16 + r) - then one sign | 7-bit magnitude byte per element (hidden bit at bit 6), face-major.
constexpr uint32_t BFP8_EXP_BYTES = 64;
constexpr uint32_t BFP8_FACE_BYTES = 256;

// Median of three sign-magnitude float bit patterns (bf16 in the low halfword, or Float32 when SIGN = 1 << 31),
// ordered through the usual monotone integer key: negative values flipped below the positives.
template <uint32_t SIGN>
FORCE_INLINE uint32_t float_bits_median3(uint32_t a, uint32_t b, uint32_t c) {
    constexpr uint32_t MASK = SIGN | (SIGN - 1);
    auto key = [](uint32_t u) { return (u & SIGN) ? (~u & MASK) : (u | SIGN); };
    const uint32_t ka = key(a), kb = key(b), kc = key(c);
    // Each test is two-sided and non-strict, so equal samples still pick the median (a == b < c returns a).
    if ((ka <= kb && kb <= kc) || (kc <= kb && kb <= ka)) {
        return b;
    }
    if ((kb <= ka && ka <= kc) || (kc <= ka && ka <= kb)) {
        return a;
    }
    return c;
}

// bfloat8_b element m (sign | magnitude) at shared exponent e -> bf16 bits, exact (<= 7 significant bits): the
// magnitude is normalized to its leading one (tt-metal's host decode, convert_bfp_to_u32).
FORCE_INLINE uint32_t bfp8_to_bf16(uint32_t m, uint32_t e) {
    uint32_t mag = m & 0x7F;
    if (mag == 0) {
        return 0;
    }
    uint32_t sh = 0;
    while ((mag & 0x40) == 0) {
        mag <<= 1;
        ++sh;
    }
    if (e <= sh) {
        return 0;  // below bf16's normal range
    }
    return ((m & 0x80) << 8) | ((e - sh) << 7) | ((mag & 0x3F) << 1);
}

// bf16 bits b -> bfloat8_b element at shared exponent e (>= b's exponent), truncated: |value| = mag * 2^(e - 133).
FORCE_INLINE uint32_t bf16_to_bfp8(uint32_t b, uint32_t e) {
    const uint32_t be = (b >> 7) & 0xFF;
    const uint32_t s = e - be + 1;
    if (be == 0 || s >= 8) {
        return 0;
    }
    const uint32_t mag = (0x80 | (b & 0x7F)) >> s;
    return mag == 0 ? 0 : (((b >> 8) & 0x80) | mag);
}

// Element offset of tile-row-0 lane l (0..31) inside a tile: faces 0 / 1 hold lanes 0..15 / 16..31.
FORCE_INLINE uint32_t row0_lane(uint32_t l) { return (l >> 4) * 256 + (l & 15); }

// Element offset of slice lane v (0 .. W*32) in row 0 of its tile (1024 elements per tile). The lanes of one half
// row (16-aligned run) are contiguous elements.
FORCE_INLINE uint32_t lane_elem(uint32_t v) { return (v >> 5) * 1024 + (v & 16) * 16 + (v & 15); }

// Row-0 lanes [v, v1) <- val, one tight store loop per contiguous half-row run (the shift-rows hot loop:
// NCRISC is in-order, so per-lane index math - not the stores - set its cost). E = 1: one element per lane;
// E = 2 (bf16 lane pairs in one word): v and v1 even.
template <uint32_t E, typename T>
FORCE_INLINE volatile tt_l1_ptr T* fill_lanes(volatile tt_l1_ptr T* base, uint32_t v, uint32_t v1, T val) {
    volatile tt_l1_ptr T* last = nullptr;
    while (v < v1) {
        const uint32_t run_end = ((v | 15) + 1) < v1 ? ((v | 15) + 1) : v1;
        volatile tt_l1_ptr T* p = base + lane_elem(v) / E;
        const uint32_t n = (run_end - v) / E;
        if (n == 16 / E) {
            // A whole half row: straight-line stores (a looped store costs the in-order core ~3 instructions).
#pragma GCC unroll 16
            for (uint32_t i = 0; i < 16 / E; ++i) {
                p[i] = val;
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                p[i] = val;
            }
        }
        last = p + n - 1;
        v = run_end;
    }
    return last;
}

// n (<= 16) words src -> dst, each xor x. Whole 8-word runs (a bf16 half row; half of a Float32 one) load every
// word before storing any, so the in-order core overlaps the L1 load latencies instead of paying one per word.
FORCE_INLINE void copy_run(volatile tt_l1_ptr uint32_t* d, volatile tt_l1_ptr uint32_t* s, uint32_t n, uint32_t x) {
    for (; n >= 8; n -= 8, d += 8, s += 8) {
        const uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
        d[0] = a0 ^ x;
        d[1] = a1 ^ x;
        d[2] = a2 ^ x;
        d[3] = a3 ^ x;
        d[4] = a4 ^ x;
        d[5] = a5 ^ x;
        d[6] = a6 ^ x;
        d[7] = a7 ^ x;
    }
    for (uint32_t i = 0; i < n; ++i) {
        d[i] = s[i] ^ x;
    }
}

// A RISC store can retire before its write reaches L1, and neither cb_push_back (a stream register) nor a later NoC
// request waits for it. A blocking load of the last store's exact address does: L1 stores complete in order, and
// Wormhole matches a pending store to a load by start address only.
template <typename T>
FORCE_INLINE void drain_store(volatile tt_l1_ptr T* last) {
    (void)ckernel::load_blocking(last);
}

// drain_store for a byte store (load_blocking is 16/32-bit): re-store the halfword holding byte b (value v) and block
// on it. The other byte is read at the halfword's start address, so a pending store there is waited for; b must be
// the highest byte stored, so b + 1 (b even) has no pending store.
FORCE_INLINE void drain_byte_store(volatile tt_l1_ptr uint8_t* b, uint8_t v) {
    const uint32_t a = reinterpret_cast<uint32_t>(b);
    volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a & ~1u);
    const uint32_t cur = *h;
    *h = static_cast<uint16_t>((a & 1) ? (cur & 0x00FFu) | (static_cast<uint32_t>(v) << 8) : (cur & 0xFF00u) | v);
    drain_store(h);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t W = get_arg(args::w);                // Wt_core: channel tiles per block
    constexpr uint32_t CHUNK_HT = get_arg(args::chunk_ht);  // h: tile rows per chunk
    constexpr bool IS_RM = get_arg(args::is_rm) != 0;
    constexpr bool HAS_GAMMA = get_arg(args::has_gamma) != 0;
    constexpr bool HAS_BETA = get_arg(args::has_beta) != 0;
    // Beta without gamma: no gamma tensor; the gamma map holds 1.0 where a gamma value would go (args header).
    constexpr bool GAMMA_ONE = get_arg(args::has_gamma) == gn_args::GAMMA_ONES;
    static_assert(!GAMMA_ONE || HAS_BETA, "a unit gamma map is only built for beta without gamma");
    // CT arg r: the gather tile rows (compute / writer only).
    constexpr uint32_t CG = get_arg(args::cg);
    constexpr uint32_t WT_TOTAL = get_arg(args::wt_total);
    constexpr uint32_t HT = get_arg(args::ht);
    constexpr uint32_t GX = get_arg(args::gx);
    constexpr uint32_t IN_PAGE_BYTES = get_arg(args::in_page_bytes);
    constexpr uint32_t P = get_arg(args::map_period);  // channels per slice (sharded: shard width)
    constexpr bool SHARDED = get_arg(args::sharded) != 0;
    // Sharded RM: partial / image-mixed tile rows are staged here (k-filled) for compute to tilize.
    constexpr bool HAS_STAGE = get_arg(args::has_stage) != 0;
    // Sharded, fully resident: the shard's pieces are walked once (no pass-2 re-read credits).
    constexpr bool OPS = get_arg(args::ops_path) != 0;
    // Formats: the input's tile bytes, gamma / beta's element bytes, layout and page bytes.
    constexpr uint32_t IN_TILE_BYTES = get_arg(args::in_tile_bytes);
    constexpr uint32_t AFF_ELEM = get_arg(args::aff_elem);
    constexpr bool AFF_TILE = get_arg(args::aff_tile) != 0;
    constexpr uint32_t AFF_PAGE_BYTES = get_arg(args::aff_page_bytes);
    // An image's true row count (RM stick paging). HT = ceil(HW / 32) tile rows per image.
    constexpr uint32_t HW = get_arg(args::hw);
    // c_non_aligned, interleaved: valid channels of the last column slice (P when C % 32 == 0). That
    // slice is partial: VC_LAST channels (whole groups) in ceil(VC_LAST / 32) tiles. Only those are read and written;
    // its pad lanes (RM: never read; TILE: unspecified padding) are lane-masked by compute after the column collapse.
    constexpr uint32_t VC_LAST = get_arg(args::vc_last);
    // bfloat8_b input (TILE, interleaved) / gamma / beta (TILE). Their staged row-0 values (the pilot k,
    // the affine maps' source) are decoded to bf16; the k-fill writes the pad rows in the input's shared-exponent form.
    constexpr bool IN_BFP8 = get_arg(args::in_bfp8) != 0;
    constexpr bool AFF_BFP8 = get_arg(args::aff_bfp8) != 0;
    // The output (written for this RISC's pass-2 share; DRAM interleaved only).
    constexpr uint32_t OUT_PAGE_BYTES = get_arg(args::out_page_bytes);

    // Input element bytes (bf16 2, Float32 4; bfloat8_b: its 1-byte mantissa, the exponents sit in the tile header).
    constexpr uint32_t IN_ELEM = IN_BFP8 ? 1 : IN_TILE_BYTES / 1024;
    // Float32 input with compute's SFPU shift: k is the sample itself, all 23 mantissa bits. Compute shifts x by it in
    // fp32 on the SFPU (pass 1 and the centred pass 2), so x - k is exact near the pilot and 0 on a constant group; a
    // k truncated by ~2^-10 |x| would leave a constant group a nonzero d whose normalize does not cancel, and Sigma d^2
    // overflows fp32 for |x| past ~1e20. The root unpacks k to DEST whole: mean = mean' + k feeds b' of the folded
    // normalize, which a Float32 block takes when its pilot sits far from its group mean (compute centred_gate).
    // Without the SFPU shift (a Float32 plan whose Float32 pilot rows miss L1), k is bf16.
    constexpr bool F32_IN = get_arg(args::sfpu_shift) != 0;
    static_assert(!F32_IN || (!IN_BFP8 && IN_ELEM == 4), "the SFPU shift runs on Float32 input only");
    constexpr uint32_t IN_HDR_BYTES = IN_BFP8 ? BFP8_EXP_BYTES : 0;  // ahead of face 0's elements
    constexpr uint32_t IN_FACE_BYTES = IN_BFP8 ? BFP8_FACE_BYTES : IN_TILE_BYTES / 4;
    constexpr uint32_t TILE_SEGMENT_BYTES = 32 * IN_ELEM;  // 32 channels of one stick
    // Pilot staging per input tile (host: Formats.pilot_tile_stage): row-0 runs of faces 0 / 1, + bfloat8_b's
    // exponent section.
    constexpr uint32_t PILOT_TILE_STAGE = gn_args::tile_stage_bytes(IN_BFP8);
    constexpr uint32_t AMAP_TILE_BYTES = 1024 * AFF_ELEM;  // one affine map tile (the map's format, bf16 for bfp8)
    constexpr uint32_t AFF_HDR_BYTES = AFF_BFP8 ? BFP8_EXP_BYTES : 0;
    constexpr uint32_t AFF_FACE_BYTES = AFF_BFP8 ? BFP8_FACE_BYTES : 256 * AFF_ELEM;
    constexpr uint32_t AFF_TILE_STAGE = gn_args::tile_stage_bytes(AFF_BFP8);  // host: Formats.aff_tile_stage
    static_assert(
        IN_BFP8 ? (IN_TILE_BYTES == BFP8_EXP_BYTES + 1024 && !IS_RM && !SHARDED) : (IN_ELEM == 2 || IN_ELEM == 4),
        "bf16 or Float32 input, or bfloat8_b TILE interleaved");
    static_assert(AFF_ELEM == 2 || AFF_ELEM == 4, "bf16 or Float32 affine maps");
    // GN_MAP_ALIASED: the group map shares dfb::gamma_rows' first W bf16 tiles (planner Plan::map_aliased). A define,
    // so other binaries are unchanged.
#ifdef GN_MAP_ALIASED
    constexpr bool MAP_ALIASED = true;
#else
    constexpr bool MAP_ALIASED = false;
#endif
    static_assert(
        !MAP_ALIASED || (SHARDED && HAS_GAMMA), "the group map is aliased onto a sharded core's gamma map only");
    static_assert(!AFF_BFP8 || (AFF_TILE && AFF_ELEM == 2), "bfloat8_b gamma / beta: TILE, decoded into bf16 maps");
    static_assert(
        !SHARDED || ((IN_ELEM == 2 || F32_IN) && !AFF_TILE),
        "sharded: bf16 input, or Float32 input with the SFPU shift, and bf16 or Float32 ROW_MAJOR gamma / beta");
    constexpr uint32_t T = CHUNK_HT * W;
    // hw_non_aligned: valid rows of each image's last tile row (0 = whole tile rows). Its pad rows are
    // k-filled in pass 1 (x - k = 0 and x * (x - k) = 0 add nothing to either moment); RM reads only the valid sticks.
    constexpr uint32_t HR = HW % 32;
    static_assert(HT * 32 == HW + (HR ? 32 - HR : 0), "HT = ceil(HW / 32)");
    // Interleaved pilot row: row 0 of the image's middle tile row (a whole row, < HW). Image row 0 is a conv output's
    // border, often tens of std from its group's mean; the pass-1 shift x + (-k) and the x * (x - k) product round
    // by ~2^-11 * |x - k|, a bias that var = Q2/n - mean'^2 and mean' = S1'/n carry in proportion to |mean - k|.
    constexpr uint32_t PILOT_ROW = 32 * (HT / 2);
    constexpr uint32_t FACE_ROW_BYTES = 16 * IN_ELEM;  // one face row of an input tile
    constexpr uint32_t SLICE_BYTES = W * TILE_SEGMENT_BYTES;
    // Per-tensor affine staging (host: affine_stage_bytes). RM: the slice's P channels from a 64 B-aligned start;
    // TILE: row 0 of faces 0 / 1 of each of the slice's W channel tiles, 64 B each (+ bfloat8_b's exponents).
    constexpr uint32_t AFFINE_STAGE_BYTES = gn_args::affine_stage_bytes(AFF_TILE, W, AFF_TILE_STAGE, P, AFF_ELEM);

#ifdef GN_ADDR_RTA
    const uint32_t in_addr = get_arg(args::in_addr);
#else
    const uint32_t in_addr = gn_args::tensor_base_address(tensor::in);
#endif
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_blocks = get_arg(args::num_blocks);
    const uint32_t row_start = get_arg(args::row_start);
    const uint32_t rows_core = get_arg(args::rows_core);
    const uint32_t resident_chunks = get_arg(args::resident_chunks);
    const uint32_t is_root = get_arg(args::is_root);
    // Sharded slice geometry (interleaved: derived per block below). Lanes count the statistic unit's groups.
    const uint32_t sh_xs = get_arg(args::xs);       // first channel of the slice
    const uint32_t sh_vc = get_arg(args::vc);       // its valid channels (padded last column: < P)
    const uint32_t sh_l0 = get_arg(args::l0);       // group lane of the first channel
    const uint32_t sh_off0 = get_arg(args::off0);   // its offset inside that group
    const uint32_t g_unit = get_arg(args::g_unit);  // group lanes of the unit
    const uint32_t rm_credit_pages = get_arg(args::rm_credit_pages);
    // The unit's core columns: the band-first core of each (pilot sources), virtual (x, y) pairs. A
    // COL_MAJOR / HEIGHT_SHARDED grid places them off the root's physical row, so each carries its own y.
    const uint32_t n_cols = get_arg(args::n_cols);
    [[maybe_unused]] const auto pilot_cores = get_arg(args::pilot_cores);  // n_cols (x, y) pairs
    const uint32_t n_staged = get_arg(args::n_staged);  // RM staged rows: (shard stick, position, sticks)
    [[maybe_unused]] const auto staged_rows = get_arg(args::staged_rows);

    // The page sizes are the buffers' own (the tensor bindings' aligned page size can differ). Gamma / beta bind
    // only when given.
#ifdef GN_ADDR_RTA
    // Compile-time varargs: the accessor layouts of input, output, gamma, beta (an absent gamma / beta: two zero
    // words, never read).
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    const auto in_acc = TensorAccessor(in_args, in_addr, IN_PAGE_BYTES);
    [[maybe_unused]] const auto out_acc = TensorAccessor(out_args, get_arg(args::out_addr), OUT_PAGE_BYTES);
    [[maybe_unused]] const auto gamma_acc = TensorAccessor(gamma_args, get_arg(args::gamma_addr), AFF_PAGE_BYTES);
    [[maybe_unused]] const auto beta_acc = TensorAccessor(beta_args, get_arg(args::beta_addr), AFF_PAGE_BYTES);
#else
    const auto in_acc = gn_args::tensor_accessor_of(tensor::in, IN_PAGE_BYTES);
    [[maybe_unused]] const auto out_acc = gn_args::tensor_accessor_of(tensor::out, OUT_PAGE_BYTES);
    [[maybe_unused]] const auto gamma_acc =
        gn_args::tensor_accessor_of(tensor::get_token_if_present<"gamma">(), AFF_PAGE_BYTES);
    [[maybe_unused]] const auto beta_acc =
        gn_args::tensor_accessor_of(tensor::get_token_if_present<"beta">(), AFF_PAGE_BYTES);
#endif
    Noc noc;

    const uint32_t num_chunks = (rows_core + CHUNK_HT - 1) / CHUNK_HT;
    const uint32_t K = resident_chunks < num_chunks ? resident_chunks : num_chunks;
    const uint32_t first_resident = num_chunks - K;
    DataflowBuffer affine_staging_dfb(dfb::affine_staging);
    const uint32_t staging = affine_staging_dfb.get_write_ptr();
    volatile tt_l1_ptr uint16_t* sv = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging);
    // k per group lane (bf16 bits; SFPU shift: Float32 bits): pilot rows, group shift and (RM staged) the k stick are
    // built from it.
    uint32_t kv[MAX_LANES];

    // Every run of slice lanes [v, ve) inside one half row (16 lanes) whose channels ch.. (relative to the slice's
    // first) belong to one group lane: f(v, ve, lane, ch). Periods of P lanes repeat the slice's vc valid channels
    // (sharded RM: k sticks per virtual row); lanes past vc in a period (a padded last column) are never visited.
    auto for_each_run = [&](uint32_t l0, uint32_t off0, uint32_t vc, auto&& f) {
        for (uint32_t p0 = 0; p0 < W * 32; p0 += P) {
            uint32_t a = 0, lane = l0, gend = CG - off0;
            while (a < vc) {
                const uint32_t b = gend < vc ? gend : vc;
                for (uint32_t v = p0 + a, ve = p0 + b, ch = a; v < ve;) {
                    const uint32_t re = ((v | 15) + 1) < ve ? ((v | 15) + 1) : ve;
                    f(v, re, lane, ch);
                    ch += re - v;
                    v = re;
                }
                a = b;
                gend += CG;
                ++lane;
            }
        }
    };

    // One output chunk at the front of dfb::output_b -> DRAM: rows_valid tile rows from image tile row row0g
    // (n * HT + row0), the writer's page walk; the slice's w_blk valid tiles of each W-tile ring row.
    auto write_b_chunk = [&](uint32_t row0g, uint32_t rows_valid, uint32_t wt0, uint32_t w_blk) {
        DataflowBuffer output_b_dfb(dfb::output_b);
        output_b_dfb.wait_front(T);
        const uint32_t src0 = output_b_dfb.get_read_ptr();
        for (uint32_t r = 0; r < rows_valid; ++r) {
            const uint32_t tile0 = (row0g + r) * WT_TOTAL + wt0;
            uint32_t src = src0 + r * W * OUT_PAGE_BYTES;
            for (uint32_t wt = 0; wt < w_blk; ++wt) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(src), out_acc, out_acc.get_aligned_page_size(), {}, {.page_id = tile0 + wt});
                src += OUT_PAGE_BYTES;
            }
        }
        noc.async_writes_flushed();
        output_b_dfb.pop_front(T);
    };

    // Group map M (W tiles): element (slice lane r, group lane l) = 1.0 iff slice lane r holds a channel of group
    // lane l (padding lanes: no one). Block-invariant (interleaved slices start on group boundaries; a sharded core
    // runs one block): built once per kernel. Compute first reads it at the collapse, so it is built off the
    // critical path, after the last pass-1 chunk push of block 0.
    auto build_map = [&](uint32_t l0, uint32_t off0, uint32_t vc) {
        MaybeDeviceZoneScope("r_map_setup");
        DataflowBuffer group_map_dfb(dfb::group_map);
        group_map_dfb.reserve_back(W);
        // Zeros: one tile from MEM_ZEROS, then whole-tile self-copies of it into the map's other W - 1 tiles and
        // (gamma) the whole affine map ring, whose off-position elements then stay zero across blocks (the one-hot
        // positions are block-invariant and the ring returns to its base). NoC writes, one state per size (each
        // issue programs only the two addresses): the write barrier does not wait on the gamma / beta read.
        const uint32_t map_base = group_map_dfb.get_write_ptr();
        noc.set_async_write_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
            CoreLocalMem<uint32_t>(map_base), MEM_ZEROS_SIZE, {});
        for (uint32_t off = 0; off < BF16_TILE_BYTES; off += MEM_ZEROS_SIZE) {
            noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                CoreLocalMem<uint32_t>(MEM_ZEROS_BASE), CoreLocalMem<uint32_t>(map_base + off), MEM_ZEROS_SIZE, {}, {});
        }
        noc.async_write_barrier();
        noc.set_async_write_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
            CoreLocalMem<uint32_t>(map_base), BF16_TILE_BYTES, {});
        for (uint32_t t = 1; t < W; ++t) {
            noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                CoreLocalMem<uint32_t>(map_base),
                CoreLocalMem<uint32_t>(map_base + t * BF16_TILE_BYTES),
                BF16_TILE_BYTES,
                {},
                {});
        }
        if constexpr (HAS_GAMMA) {
            // The affine maps in 2 KB steps of the zero tile (a Float32 map tile is two of them).
            constexpr uint32_t AMAP_TILES = (HAS_BETA ? 2 : 1) * W;
            DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
            gamma_rows_dfb.reserve_back(AMAP_TILES);
            const uint32_t am_base = gamma_rows_dfb.get_write_ptr();
            for (uint32_t off = 0; off < AMAP_TILES * AMAP_TILE_BYTES; off += BF16_TILE_BYTES) {
                noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                    CoreLocalMem<uint32_t>(map_base), CoreLocalMem<uint32_t>(am_base + off), BF16_TILE_BYTES, {}, {});
            }
        }
        noc.async_write_barrier();
        volatile tt_l1_ptr uint16_t* map = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(map_base);
        // Row r = v & 31 of tile v >> 5 has its one at column `lane`: per run, one strided store loop (16 elements
        // per face row).
        volatile tt_l1_ptr uint16_t* last = nullptr;
        for_each_run(l0, off0, vc, [&](uint32_t v, uint32_t ve, uint32_t lane, uint32_t) {
            const uint32_t r = v & 31;
            volatile tt_l1_ptr uint16_t* p =
                map + (v >> 5) * 1024 + ((r >> 4) * 2 + (lane >> 4)) * 256 + (r & 15) * 16 + (lane & 15);
            for (uint32_t i = 0, n = ve - v; i < n; ++i) {
                p[i * 16] = BF16_ONE;
            }
            last = p + (ve - v - 1) * 16;
        });
        if (last != nullptr) {
            drain_store(last);
        }
        group_map_dfb.push_back(W);
    };

#ifdef GN_MAP_ALIASED
    // Wait until compute pops the group map, then put its ones back to zero, so the gamma / beta maps built over the
    // same bytes have zeros off their own positions. The map CB spans the whole dfb::gamma_rows allocation, so waiting
    // for W free pages would not wait at all: wait for every page.
    auto release_map = [&](uint32_t l0, uint32_t off0, uint32_t vc) {
        MaybeDeviceZoneScope("r_map_release");
        constexpr uint32_t AMAP_TILES = (HAS_BETA ? 2 : 1) * W;
        constexpr uint32_t MAP_CB_PAGES = AMAP_TILES * AMAP_TILE_BYTES / BF16_TILE_BYTES;
        DataflowBuffer group_map_dfb(dfb::group_map);
        DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
        group_map_dfb.reserve_back(MAP_CB_PAGES);
        volatile tt_l1_ptr uint16_t* map =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gamma_rows_dfb.get_write_ptr());
        for_each_run(l0, off0, vc, [&](uint32_t v, uint32_t ve, uint32_t lane, uint32_t) {
            const uint32_t r = v & 31;
            volatile tt_l1_ptr uint16_t* p =
                map + (v >> 5) * 1024 + ((r >> 4) * 2 + (lane >> 4)) * 256 + (r & 15) * 16 + (lane & 15);
            for (uint32_t i = 0, n = ve - v; i < n; ++i) {
                p[i * 16] = 0;
            }
        });
    };
#endif

    // ---------------- Shift rows from kv: lane v -> k of its group lane ----------------
    // dfb::pilot_rows (bf16): -k (sign bit flipped: exact), the srcB operand of pass 1's x + (-k), a row broadcast:
    // the unpacker reads only row 0 (faces 0/1), so rows 1..31 are never zeroed (Float32 input: rows 0..3, read by
    // the SFPU; rows 4..31 are copied to DEST but never read). Padding lanes keep whatever they
    // held (compute masks / skips them). dfb::group_shift (root, Float32): +k per group lane in row 0, 0 past the
    // unit's lanes (rows 1..31 stay zero).
    auto build_shift_rows = [&](uint32_t l0, uint32_t off0, uint32_t vc, uint32_t lanes, uint32_t blk) {
        {
            MaybeDeviceZoneScope("r_shift_rows");
            DataflowBuffer pilot_rows_dfb(dfb::pilot_rows);
            pilot_rows_dfb.reserve_back(W);
            const uint32_t pbase = pilot_rows_dfb.get_write_ptr();
            volatile tt_l1_ptr uint32_t* last32 = nullptr;
            volatile tt_l1_ptr uint16_t* last16 = nullptr;
            for_each_run(l0, off0, vc, [&](uint32_t v, uint32_t ve, uint32_t lane, uint32_t) {
                const uint32_t nk16 = kv[lane] ^ 0x8000u;  // -k
                if constexpr (F32_IN) {
                    // -k on rows 0..3 of faces 0 / 1: compute's SFPU reads it as one 4-row vector per face and parity.
                    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pbase);
                    for (uint32_t r = 0; r < 4; ++r) {
                        last32 = fill_lanes<1>(p + r * 16, v, ve, kv[lane] ^ 0x80000000u);
                    }
                } else if constexpr (CG % 2 == 0) {
                    // Even groups: lanes (v, v + 1), v even, share a group and one word of a face row.
                    last32 = fill_lanes<2>(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pbase), v, ve, nk16 | (nk16 << 16));
                } else {
                    last16 = fill_lanes<1>(
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pbase), v, ve, static_cast<uint16_t>(nk16));
                }
            });
            if (last32 != nullptr) {
                drain_store(last32);
            }
            if (last16 != nullptr) {
                drain_store(last16);
            }
            pilot_rows_dfb.push_back(W);  // compute's pass-1 moments walk starts here
        }
        if (is_root) {
            DataflowBuffer group_shift_dfb(dfb::group_shift);
            group_shift_dfb.reserve_back(1);
            const uint32_t gs = group_shift_dfb.get_write_ptr();
            if (blk == 0) {
                // Without EXACT_MOMENTS, compute forms -k on every row as (-1 tile) x [k row; zeros]; with it, compute
                // copies the tile to DEST as is. Rows 1..31 must be zero (once: only row 0 is rewritten per block)
                // and nothing is replicated. NoC writes from
                // MEM_ZEROS, as in build_map (no gamma / beta read is in flight yet).
                noc.set_async_write_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                    CoreLocalMem<uint32_t>(gs), MEM_ZEROS_SIZE, {});
                for (uint32_t off = 0; off < F32_TILE_BYTES; off += MEM_ZEROS_SIZE) {
                    noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        CoreLocalMem<uint32_t>(MEM_ZEROS_BASE),
                        CoreLocalMem<uint32_t>(gs + off),
                        MEM_ZEROS_SIZE,
                        {},
                        {});
                }
                noc.async_write_barrier();
            }
            volatile tt_l1_ptr uint32_t* gv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gs);
            for (uint32_t g = 0; g < 32; ++g) {
                gv[row0_lane(g)] = g < lanes ? (F32_IN ? kv[g] : kv[g] << 16) : 0;
            }
            drain_store(gv + row0_lane(31));
            group_shift_dfb.push_back(1);
        }
    };

    // gamma / beta slices [xs, xs + vc) -> staging. RM: one read from a 64 B-aligned start (never past the slice's
    // valid channels); TILE (DRAM interleaved: xs a tile multiple): the row-0 run of faces 0 / 1 of each channel
    // tile, 64 B each, staged 128 B per tile.
    auto issue_affine_reads = [&](uint32_t xs, uint32_t vc) {
        if constexpr (HAS_GAMMA) {
            if constexpr (AFF_TILE) {
                // Per tile (AFF_TILE_STAGE): faces 0 / 1 at +0 / +64; bfloat8_b: the exponent section at +128.
                const uint32_t t0 = xs >> 5;
                const uint32_t nt = ((xs & 31) + vc + 31) >> 5;
                for (uint32_t t = 0; t < nt; ++t) {
                    for (uint32_t f = 0; f < (AFF_BFP8 ? 3u : 2u); ++f) {
                        const uint32_t dst = staging + t * AFF_TILE_STAGE + f * ROW0_READ_BYTES;
                        const uint32_t off = f < 2 ? AFF_HDR_BYTES + f * AFF_FACE_BYTES : 0;
                        if constexpr (!GAMMA_ONE) {
                            noc.async_read(
                                gamma_acc,
                                CoreLocalMem<uint32_t>(dst),
                                ROW0_READ_BYTES,
                                {.page_id = t0 + t, .offset_bytes = off},
                                {});
                        }
                        if constexpr (HAS_BETA) {
                            noc.async_read(
                                beta_acc,
                                CoreLocalMem<uint32_t>(dst + AFFINE_STAGE_BYTES),
                                ROW0_READ_BYTES,
                                {.page_id = t0 + t, .offset_bytes = off},
                                {});
                        }
                    }
                }
            } else {
                const uint32_t lo = (xs * AFF_ELEM) & ~(ALIGN - 1);
                const uint32_t len = ((xs + vc) * AFF_ELEM - lo + ALIGN - 1) & ~(ALIGN - 1);
                if constexpr (!GAMMA_ONE) {
                    noc.async_read(
                        gamma_acc, CoreLocalMem<uint32_t>(staging), len, {.page_id = 0, .offset_bytes = lo}, {});
                }
                if constexpr (HAS_BETA) {
                    noc.async_read(
                        beta_acc,
                        CoreLocalMem<uint32_t>(staging + AFFINE_STAGE_BYTES),
                        len,
                        {.page_id = 0, .offset_bytes = lo},
                        {});
                }
            }
        }
    };

    // Staged element (AFF_ELEM bytes) index of slice channel xs + ch (issue_affine_reads' layout).
    auto aff_idx = [](uint32_t xs, uint32_t ch) -> uint32_t {
        if constexpr (AFF_TILE) {
            const uint32_t cl = (xs & 31) + ch;
            return ((cl >> 5) * AFF_TILE_STAGE + ((cl >> 4) & 1) * ROW0_READ_BYTES) / AFF_ELEM + (cl & 15);
        } else {
            return ((xs * AFF_ELEM) & (ALIGN - 1)) / AFF_ELEM + ch;
        }
    };

    // ---------------- Affine expand maps ----------------
    // dfb::gamma_rows holds the expand matmul's in1, [group lane x channel] per tile (not transposed): W "gamma map"
    // tiles, element (g(c), lane of c) = gamma[c], then (beta) W "beta map" tiles with row 0 = -beta[c]. compute:
    // a = rstd x gmap, b' = [mean*rstd, e] x [gmap; bmap] (e = 1), so b' = mean*rstd*gamma - beta. Adjacent channels
    // of one group are adjacent halfwords of one row, so both maps are word copies of the staged slice (even
    // groups; every Float32 run). Padding lanes stay zero (the ring was zeroed once by build_map).
    auto build_affine = [&](uint32_t xs, uint32_t l0, uint32_t off0, uint32_t vc) {
        if constexpr (HAS_GAMMA) {
            MaybeDeviceZoneScope("r_affine");
            constexpr uint32_t AMAP_TILES = (HAS_BETA ? 2 : 1) * W;
            DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
            gamma_rows_dfb.reserve_back(AMAP_TILES);
            noc.async_read_barrier();
            if constexpr (AFF_BFP8) {
                // bfloat8_b gamma / beta: each staged face's 16 row-0 mantissas -> 16 bf16 values over the same 64 B
                // run (loaded before the stores), with the face row's shared exponent (+128); the map build below
                // then reads bf16 (AFF_ELEM = 2).
                const uint32_t nt = ((xs & 31) + vc + 31) >> 5;
                for (uint32_t s = GAMMA_ONE ? 1u : 0u; s < (HAS_BETA ? 2u : 1u); ++s) {
                    for (uint32_t t = 0; t < nt; ++t) {
                        const uint32_t tb = staging + s * AFFINE_STAGE_BYTES + t * AFF_TILE_STAGE;
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t e =
                                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tb + 2 * ROW0_READ_BYTES)[f * 16];
                            volatile tt_l1_ptr uint32_t* w =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb + f * ROW0_READ_BYTES);
                            const uint32_t m[4] = {w[0], w[1], w[2], w[3]};
                            for (uint32_t i = 0; i < 8; ++i) {
                                const uint32_t q = m[i >> 1] >> ((i & 1) * 16);
                                w[i] = bfp8_to_bf16(q & 0xFF, e) | (bfp8_to_bf16((q >> 8) & 0xFF, e) << 16);
                            }
                        }
                    }
                }
            }
            const uint32_t am = gamma_rows_dfb.get_write_ptr();
            volatile tt_l1_ptr uint32_t* last32 = nullptr;
            volatile tt_l1_ptr uint16_t* last16 = nullptr;
            if constexpr (AFF_ELEM == 4 || CG % 2 == 0) {
                // Runs of one group inside one half row (<= 16 lanes; bf16: 8 words - the run starts, the skew and
                // CG are even, so a word never straddles a group; Float32: one word per lane): gamma -> row g(c) of
                // the gamma map, -beta -> row 0 of the beta map, both at the run's own face-row positions.
                constexpr uint32_t EPW = 4 / AFF_ELEM;  // elements per word
                constexpr uint32_t NEG = AFF_ELEM == 4 ? 0x80000000u : 0x80008000u;
                volatile tt_l1_ptr uint32_t* gs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging);
                volatile tt_l1_ptr uint32_t* bs =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging + AFFINE_STAGE_BYTES);
                volatile tt_l1_ptr uint32_t* gm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(am);
                volatile tt_l1_ptr uint32_t* bm =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(am + W * AMAP_TILE_BYTES);
                for_each_run(l0, off0, vc, [&](uint32_t v, uint32_t ve, uint32_t lane, uint32_t ch) {
                    const uint32_t nw = (ve - v) / EPW;
                    const uint32_t w = aff_idx(xs, ch) / EPW;
                    // Word of (tile v >> 5, half (v >> 4) & 1, row 0, lane v & 15).
                    const uint32_t base = ((v >> 5) * 1024 + ((v >> 4) & 1) * 256 + (v & 15)) / EPW;
                    volatile tt_l1_ptr uint32_t* gd = gm + base + ((lane >> 4) * 512 + (lane & 15) * 16) / EPW;
                    if constexpr (GAMMA_ONE) {
                        constexpr uint32_t ONE = AFF_ELEM == 4 ? 0x3F800000u : (BF16_ONE << 16) | BF16_ONE;
                        for (uint32_t i = 0; i < nw; ++i) {
                            gd[i] = ONE;
                        }
                    } else {
                        copy_run(gd, gs + w, nw, 0);
                    }
                    if constexpr (HAS_BETA) {
                        copy_run(bm + base, bs + w, nw, NEG);  // -beta
                    }
                    if (nw != 0) {
                        last32 = (HAS_BETA ? bm + base : gd) + nw - 1;
                    }
                });
            } else {
                volatile tt_l1_ptr uint16_t* gs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging);
                volatile tt_l1_ptr uint16_t* bs =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging + AFFINE_STAGE_BYTES);
                volatile tt_l1_ptr uint16_t* gm = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(am);
                volatile tt_l1_ptr uint16_t* bm =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(am + W * AMAP_TILE_BYTES);
                for_each_run(l0, off0, vc, [&](uint32_t v, uint32_t ve, uint32_t lane, uint32_t ch) {
                    for (uint32_t i = 0; v + i < ve; ++i) {
                        const uint32_t col = ((v + i) >> 5) * 1024 + row0_lane((v + i) & 31);
                        const uint32_t si = aff_idx(xs, ch + i);
                        if constexpr (GAMMA_ONE) {
                            gm[col + (lane >> 4) * 512 + (lane & 15) * 16] = BF16_ONE;
                        } else {
                            gm[col + (lane >> 4) * 512 + (lane & 15) * 16] = gs[si];
                        }
                        if constexpr (HAS_BETA) {
                            bm[col] = bs[si] ^ 0x8000;  // -beta
                        }
                    }
                    const uint32_t col = ((ve - 1) >> 5) * 1024 + row0_lane((ve - 1) & 31);
                    last16 = HAS_BETA ? bm + col : gm + col + (lane >> 4) * 512 + (lane & 15) * 16;
                });
            }
            if (last32 != nullptr) {
                drain_store(last32);
            }
            if (last16 != nullptr) {
                drain_store(last16);
            }
            gamma_rows_dfb.push_back(AMAP_TILES);
        }
    };

    if constexpr (SHARDED) {
        // ================= Sharded: one block, the core's own shard =================
        // ---------------- Pilot: k of each group lane, x[band row 0, first channel of the group] ----------------
        // Read from the unit core holding the group's first channel (the band's first core row, whose shard row 0 is
        // an image's row 0). Lane l's first channel is l * CG past the unit's first column. The unit root reads
        // every lane (its group shift), others only their own. RM: one read per source column of the 16 B-aligned
        // span of stick 0 holding its lanes' channels (packed from the staging base); TILE: one 16 B slot per lane
        // (tile row 0 of faces 0/1: not contiguous across tiles). kv[l] = the staging halfword index of the lane's
        // sample (its low halfword for Float32) until the barrier. The pilot gates pass 1's moments (the unpacker
        // waits on it right after its tilize), so the reads go out first and the pass-1 credit push below covers
        // their flight (measured: per-lane RM reads cost ~200 ns of issue on a 4-lane core).
        const uint32_t n_own = (sh_off0 + sh_vc + CG - 1) / CG;
        const uint32_t la = is_root ? 0 : sh_l0;
        const uint32_t lb = is_root ? g_unit : sh_l0 + n_own;
        {
            uint32_t l = la, c = la * CG;
            if constexpr (IS_RM) {
                uint32_t pos = 0;
                while (l < lb) {
                    const uint32_t col = c / P;  // (a group wider than a column skips columns)
                    const uint32_t col_base = col * P;
                    const uint32_t lc = l;
                    for (; l < lb && c < col_base + P; ++l, c += CG) {
                        kv[l] = c - col_base;  // local channel in the source stick
                    }
                    const uint32_t b0 = (kv[lc] * IN_ELEM) & ~15u;
                    const uint32_t b1 = (kv[l - 1] * IN_ELEM + IN_ELEM + 15) & ~15u;
                    const uint32_t src_x = pilot_cores[gn_args::PILOT_CORE_WORDS * col];
                    const uint32_t src_y = pilot_cores[gn_args::PILOT_CORE_WORDS * col + 1];
                    noc.async_read(
                        UnicastEndpoint{},
                        CoreLocalMem<uint32_t>(staging + pos),
                        b1 - b0,
                        {.noc_x = src_x, .noc_y = src_y, .addr = in_addr + b0},
                        {});
                    for (uint32_t j = lc; j < l; ++j) {
                        kv[j] = (pos + kv[j] * IN_ELEM - b0) >> 1;
                    }
                    pos += b1 - b0;
                }
            } else {
                uint32_t col = c / P, col_end = (col + 1) * P, state_col = ~0u;
                uint32_t state_x = 0, state_y = 0;
                for (; l < lb; ++l, c += CG) {
                    while (c >= col_end) {
                        ++col;
                        col_end += P;
                    }
                    const uint32_t cl = c - (col_end - P);  // local channel in the source shard
                    const uint32_t off =
                        (cl >> 5) * IN_TILE_BYTES + ((cl >> 4) & 1) * IN_FACE_BYTES + (cl & 15) * IN_ELEM;
                    kv[l] = l * (PILOT_SLOT_BYTES / 2) + ((off & 15) >> 1);
                    if (col != state_col) {
                        state_x = pilot_cores[gn_args::PILOT_CORE_WORDS * col];
                        state_y = pilot_cores[gn_args::PILOT_CORE_WORDS * col + 1];
                        noc.set_async_read_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                            UnicastEndpoint{}, PILOT_SLOT_BYTES, {.noc_x = state_x, .noc_y = state_y, .addr = in_addr});
                        state_col = col;
                    }
                    noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        UnicastEndpoint{},
                        CoreLocalMem<uint32_t>(staging + l * PILOT_SLOT_BYTES),
                        PILOT_SLOT_BYTES,
                        {.noc_x = state_x, .noc_y = state_y, .addr = in_addr + (off & ~15u)},
                        {});
                }
            }
        }
        // The middle and last channel of each lane's group (k = the median of the three samples): one 16 B slot each
        // in dfb::pilot_rows, which nothing reads before build_shift_rows overwrites it (one block per kernel).
        // (col, byte offset in the source shard, scratch slot) of sample j (0: middle, 1: last) of lane l.
        [[maybe_unused]] auto extra_sample = [&](uint32_t l, uint32_t j, uint32_t& col) {
            const uint32_t c = l * CG + (j == 0 ? CG / 2 : CG - 1);
            col = c / P;
            const uint32_t cl = c - col * P;
            return IS_RM ? cl * IN_ELEM
                         : (cl >> 5) * IN_TILE_BYTES + ((cl >> 4) & 1) * IN_FACE_BYTES + (cl & 15) * IN_ELEM;
        };
        [[maybe_unused]] uint32_t kscratch = 0;
        if constexpr (CG > 1) {
            static_assert(2 * MAX_LANES * PILOT_SLOT_BYTES <= 2048, "extra pilot slots fit one bf16 pilot page");
            DataflowBuffer pilot_rows_dfb(dfb::pilot_rows);
            pilot_rows_dfb.reserve_back(W);
            kscratch = pilot_rows_dfb.get_write_ptr();
            // Per sample j the source column only grows with l: one NoC state per column run (the unit root issues
            // 2 * g_unit reads ahead of the pass-1 walk).
            for (uint32_t j = 0; j < 2; ++j) {
                uint32_t state_col = ~0u;
                uint32_t state_x = 0, state_y = 0;
                for (uint32_t l = la; l < lb; ++l) {
                    uint32_t col;
                    const uint32_t off = extra_sample(l, j, col);
                    if (col != state_col) {
                        state_x = pilot_cores[gn_args::PILOT_CORE_WORDS * col];
                        state_y = pilot_cores[gn_args::PILOT_CORE_WORDS * col + 1];
                        noc.set_async_read_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                            UnicastEndpoint{}, PILOT_SLOT_BYTES, {.noc_x = state_x, .noc_y = state_y, .addr = in_addr});
                        state_col = col;
                    }
                    noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        UnicastEndpoint{},
                        CoreLocalMem<uint32_t>(kscratch + (2 * l + j) * PILOT_SLOT_BYTES),
                        PILOT_SLOT_BYTES,
                        {.noc_x = state_x, .noc_y = state_y, .addr = in_addr + (off & ~15u)},
                        {});
                }
            }
        }

        // Pass-1 credits: the chunks are resident in this core's shard, so a credit push is all compute needs.
        if constexpr (!IS_RM) {
            DataflowBuffer x_dfb(dfb::input_tiles);
            DataflowBuffer input_keep_dfb(dfb::input_keep);
            x_dfb.reserve_back(num_chunks * T);
            input_keep_dfb.reserve_back(num_chunks * T);
            x_dfb.push_back(num_chunks * T);
            input_keep_dfb.push_back(num_chunks * T);
        } else {
            const uint32_t pages = OPS ? rm_credit_pages : num_chunks * T;
            DataflowBuffer rm_dfb(dfb::input_rm);
            rm_dfb.reserve_back(pages);
            rm_dfb.push_back(pages);
        }

        noc.async_read_barrier();
        auto staged = [](volatile tt_l1_ptr uint16_t* h, uint32_t i) {
            return F32_IN ? (static_cast<uint32_t>(h[i + 1]) << 16) | h[i] : static_cast<uint32_t>(h[i]);
        };
        for (uint32_t l = la; l < lb; ++l) {
            kv[l] = staged(sv, kv[l]);
            if constexpr (CG > 1) {
                volatile tt_l1_ptr uint16_t* ks = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(kscratch);
                uint32_t s[2];
                for (uint32_t j = 0; j < 2; ++j) {
                    uint32_t col;
                    const uint32_t off = extra_sample(l, j, col);
                    s[j] = staged(ks, (2 * l + j) * (PILOT_SLOT_BYTES / 2) + ((off & 15) >> 1));
                }
                kv[l] = float_bits_median3<F32_IN ? 0x80000000u : 0x8000u>(kv[l], s[0], s[1]);
            }
        }
        build_shift_rows(sh_l0, sh_off0, sh_vc, g_unit, 0);

        if constexpr (HAS_STAGE) {
            // ---------------- Staged tile rows (RM): partial tail / image-mixed rows ----------------
            // A staged row = the segment's sticks of one tile-row position, every other stick the k stick (x - k = 0
            // and x * (x - k) = 0: contributes nothing to the moments). The k stick (channel c -> k of its group, 0 on
            // padding channels; in the input's format) is built over the pilot slots, doubled into a full template
            // row after the staged rows, then each staged row = template prefix + shard sticks + template suffix
            // (local NoC copies).
            MaybeDeviceZoneScope("r_stage_rows");
            constexpr uint32_t STICK = P * IN_ELEM;
            constexpr uint32_t TR_BYTES = W * IN_TILE_BYTES;  // 32k sticks
            {
                [[maybe_unused]] volatile tt_l1_ptr uint32_t* sv32 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging);
                uint32_t a = 0, lane = sh_l0, gend = CG - sh_off0;
                while (a < sh_vc) {
                    const uint32_t b = gend < sh_vc ? gend : sh_vc;
                    for (uint32_t ch = a; ch < b; ++ch) {
                        if constexpr (F32_IN) {
                            sv32[ch] = kv[lane];
                        } else {
                            sv[ch] = kv[lane];
                        }
                    }
                    a = b;
                    gend += CG;
                    ++lane;
                }
                for (uint32_t ch = sh_vc; ch < P; ++ch) {
                    if constexpr (F32_IN) {
                        sv32[ch] = 0;
                    } else {
                        sv[ch] = 0;
                    }
                }
                // Channel P - 1 is the last store of the two loops; the NoC write below reads the stick.
                if constexpr (F32_IN) {
                    drain_store(sv32 + P - 1);
                } else {
                    drain_store(sv + P - 1);
                }
            }
            DataflowBuffer st_dfb(dfb::rm_stage_in);
            st_dfb.reserve_back(n_staged * W);
            const uint32_t stage_base = st_dfb.get_write_ptr();
            const uint32_t tmpl = stage_base + n_staged * TR_BYTES;
            noc.async_write(CoreLocalMem<uint32_t>(staging), CoreLocalMem<uint32_t>(tmpl), STICK, {}, {});
            noc.async_write_barrier();
            for (uint32_t m = STICK; m < TR_BYTES; m *= 2) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(tmpl),
                    CoreLocalMem<uint32_t>(tmpl + m),
                    m < TR_BYTES - m ? m : TR_BYTES - m,
                    {},
                    {});
                noc.async_write_barrier();
            }
            for (uint32_t i = 0; i < n_staged; ++i) {
                const uint32_t row = gn_args::STAGED_ROW_WORDS * i;
                const uint32_t src = staged_rows[row] * STICK;
                const uint32_t pos = staged_rows[row + 1] * STICK;
                const uint32_t len = staged_rows[row + 2] * STICK;
                const uint32_t dst = stage_base + i * TR_BYTES;
                if (pos > 0) {
                    noc.async_write(CoreLocalMem<uint32_t>(tmpl), CoreLocalMem<uint32_t>(dst), pos, {}, {});
                }
                // The shard's sticks: a read of this core's own L1 by NoC address, so the transfer's local side is
                // the stage row (the shard tail past its whole tile rows lies beyond the shard-backed CB).
                noc.async_read(CoreLocalMem<uint32_t>(in_addr + src), CoreLocalMem<uint32_t>(dst + pos), len, {}, {});
                if (pos + len < TR_BYTES) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(tmpl + pos + len),
                        CoreLocalMem<uint32_t>(dst + pos + len),
                        TR_BYTES - pos - len,
                        {},
                        {});
                }
            }
            noc.async_write_barrier();
            noc.async_read_barrier();
            st_dfb.push_back(n_staged * W);
        }

        // After the pilot work (which frees the staging): the gamma / beta slices' DRAM reads land behind the map
        // build instead of in front of the affine build.
        issue_affine_reads(sh_xs, sh_vc);
        build_map(sh_l0, sh_off0, sh_vc);
#ifdef GN_MAP_ALIASED
        release_map(sh_l0, sh_off0, sh_vc);
#endif
        build_affine(sh_xs, sh_l0, sh_off0, sh_vc);

        if constexpr (IS_RM && !OPS) {
            // Pass-2 re-read credits (partial residency): the shard FIFO wraps to the non-resident head; each
            // reserve waits for compute to free the ring slot.
            DataflowBuffer rm_dfb(dfb::input_rm);
            for (uint32_t j = 0; j < first_resident; ++j) {
                rm_dfb.reserve_back(T);
                rm_dfb.push_back(T);
            }
        }
        return;
    }

    // k of group lane l < g_blk (the slice's groups; slices start on group boundaries) = the median of the staged
    // pilot samples of its first, middle and last channel, as bf16: a Float32 sample's upper halfword. One sample
    // can sit tens of std from its group mean, and pass 1's x + (-k) keeps ~11 bits of the larger operand, so a k
    // far out drags the variance; the median needs two of three samples out. Every core reads the same row, so
    // they all agree on k with no exchange. TILE staging holds 64 B of row 0 of faces 0 / 1
    // per tile. Lanes >= g_blk are never read: the pilot / k rows walk only the slice's vc valid channels and the
    // group shift writes k = 0 there (a partial last slice's spare lanes see zero sums, so finite statistics).
    // bfloat8_b: the sample decoded with its face row's shared exponent (exact in bf16). With HR != 0 every k is then
    // truncated to one common exponent k_exp (the largest), so the k-fill can write any pad face row - whose 16 lanes
    // may span several groups - with a single shared exponent and every k exactly; k is only a shift, so the
    // quantized k' is used everywhere k is (pilot rows, group shift, pad rows) and the moments stay exact.
    uint32_t k_exp = 0;
    // The staged sample of slice channel c.
    auto pilot_sample = [&](uint32_t c) -> uint32_t {
        if constexpr (IN_BFP8) {
            const uint32_t tb = staging + (c >> 5) * PILOT_TILE_STAGE;
            const uint32_t f = (c >> 4) & 1;
            volatile tt_l1_ptr uint8_t* b8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tb);
            return bfp8_to_bf16(b8[f * ROW0_READ_BYTES + (c & 15)], b8[2 * ROW0_READ_BYTES + f * 16]);
        } else {
            const uint32_t byte =
                IS_RM ? c * IN_ELEM
                      : (c >> 5) * PILOT_TILE_STAGE + ((c >> 4) & 1) * ROW0_READ_BYTES + (c & 15) * IN_ELEM;
            if constexpr (F32_IN) {
                return (static_cast<uint32_t>(sv[(byte >> 1) + 1]) << 16) | sv[byte >> 1];
            } else {
                return sv[(byte + IN_ELEM - 2) >> 1];
            }
        }
    };
    auto extract_kv = [&](uint32_t g_blk) {
        for (uint32_t l = 0; l < g_blk; ++l) {
            const uint32_t c = l * CG;
            kv[l] = float_bits_median3<F32_IN ? 0x80000000u : 0x8000u>(
                pilot_sample(c), pilot_sample(c + CG / 2), pilot_sample(c + CG - 1));
        }
        if constexpr (IN_BFP8 && HR != 0) {
            k_exp = 0;
            for (uint32_t l = 0; l < g_blk; ++l) {
                const uint32_t e = (kv[l] >> 7) & 0xFF;
                k_exp = e > k_exp ? e : k_exp;
            }
            for (uint32_t l = 0; l < g_blk; ++l) {
                kv[l] = bfp8_to_bf16(bf16_to_bfp8(kv[l], k_exp), k_exp);
            }
        }
    };

    // hw_non_aligned: the pass-1 copy of an image's last tile row (ring tile row `lr` of the chunk at
    // `base`) gets k in its pad rows HR..31, so they add nothing to S1' = Sigma (x - k) or T2 = Sigma x * (x - k) and
    // n stays HW * Cg (TILE padding is unspecified; RM never read those sticks). The same mechanism as the sharded RM
    // staged rows; the moments program itself is unchanged. The k row (lane v -> k of its group, in
    // the input's format) is built in the staging, free between the pilot (step 0) and the affine reads issued after
    // the last pass-1 push; local NoC writes then copy it over the pad: RM, one per pad stick; TILE, one per pad face
    // row (16 lanes) per tile. The writes complete before the chunk's push.
    [[maybe_unused]] auto k_fill_last_row = [&](uint32_t base, uint32_t lr, uint32_t vc, uint32_t w_blk) {
        MaybeDeviceZoneScope("r_k_fill");
        [[maybe_unused]] volatile tt_l1_ptr uint8_t* last8 = nullptr;
        [[maybe_unused]] uint8_t last8_val = 0;
        [[maybe_unused]] volatile tt_l1_ptr uint32_t* last32 = nullptr;
        [[maybe_unused]] volatile tt_l1_ptr uint16_t* last16 = nullptr;
        for_each_run(0, 0, vc, [&](uint32_t v, uint32_t ve, uint32_t lane, uint32_t) {
            if constexpr (IN_BFP8) {
                // Mantissa bytes at the common exponent k_exp (exact: kv was truncated to it by extract_kv).
                volatile tt_l1_ptr uint8_t* kr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(staging);
                const uint8_t kb = static_cast<uint8_t>(bf16_to_bfp8(kv[lane], k_exp));
                for (uint32_t i = v; i < ve; ++i) {
                    kr[i] = kb;
                }
                last8 = kr + ve - 1;
                last8_val = kb;
            } else if constexpr (IN_ELEM == 4) {
                volatile tt_l1_ptr uint32_t* kr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging);
                for (uint32_t i = v; i < ve; ++i) {
                    kr[i] = F32_IN ? kv[lane] : kv[lane] << 16;
                }
                last32 = kr + ve - 1;
            } else {
                for (uint32_t i = v; i < ve; ++i) {
                    sv[i] = static_cast<uint16_t>(kv[lane]);
                }
                last16 = sv + ve - 1;
            }
        });
        // The NoC writes below read the k row. for_each_run walks v upward, so the last store is the highest byte.
        if constexpr (IN_BFP8) {
            if (last8 != nullptr) {
                drain_byte_store(last8, last8_val);
            }
        } else if constexpr (IN_ELEM == 4) {
            if (last32 != nullptr) {
                drain_store(last32);
            }
        } else {
            if (last16 != nullptr) {
                drain_store(last16);
            }
        }
        if constexpr (IS_RM) {
            for (uint32_t s = HR; s < 32; ++s) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(staging),
                    CoreLocalMem<uint32_t>(base + (lr * 32 + s) * SLICE_BYTES),
                    SLICE_BYTES,
                    {},
                    {});
            }
        } else {
            [[maybe_unused]] volatile tt_l1_ptr uint8_t* last_ex = nullptr;
            noc.set_async_write_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                CoreLocalMem<uint32_t>(base), FACE_ROW_BYTES, {});
            for (uint32_t wt = 0; wt < w_blk; ++wt) {
                const uint32_t tile = base + (lr * W + wt) * IN_TILE_BYTES;
                for (uint32_t r = HR; r < 32; ++r) {
                    const uint32_t row = tile + IN_HDR_BYTES + (r >> 4) * 2 * IN_FACE_BYTES + (r & 15) * FACE_ROW_BYTES;
                    noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        CoreLocalMem<uint32_t>(staging + wt * 32 * IN_ELEM),
                        CoreLocalMem<uint32_t>(row),
                        FACE_ROW_BYTES,
                        {},
                        {});
                    noc.async_write_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        CoreLocalMem<uint32_t>(staging + (wt * 32 + 16) * IN_ELEM),
                        CoreLocalMem<uint32_t>(row + IN_FACE_BYTES),
                        FACE_ROW_BYTES,
                        {},
                        {});
                    if constexpr (IN_BFP8) {
                        // The two pad face rows' shared exponents (bytes of the header: no NoC-aligned run).
                        volatile tt_l1_ptr uint8_t* ex = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile);
                        const uint32_t f0 = (r >> 4) * 2;
                        ex[f0 * 16 + (r & 15)] = static_cast<uint8_t>(k_exp);
                        ex[(f0 + 1) * 16 + (r & 15)] = static_cast<uint8_t>(k_exp);
                        last_ex = ex + (f0 + 1) * 16 + (r & 15);
                    }
                }
            }
            if constexpr (IN_BFP8) {
                // The chunk's push makes the exponents visible to the unpacker; the last one (tile w_blk - 1, row 31:
                // header byte 63) is the highest byte stored in that tile.
                if (last_ex != nullptr) {
                    drain_byte_store(last_ex, static_cast<uint8_t>(k_exp));
                }
            }
        }
        noc.async_write_barrier();
    };

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        MaybeDeviceZoneScope("r_block");
        const uint32_t unit = unit_start + blk;
        const uint32_t n = unit / GX;
        const uint32_t c_start = (unit % GX) * P;  // first channel of the slice
        const uint32_t wt0 = c_start / 32;         // its tile column (P = W*32 whenever the input is tiled in DRAM)
        // The last slice of a C % 32 != 0 input holds VC_LAST channels (g_blk whole groups) in w_blk
        // tiles; every other slice is P channels, W tiles.
        const uint32_t vc = unit % GX == GX - 1 ? VC_LAST : P;
        const uint32_t w_blk = (vc + 31) / 32;
        const uint32_t g_blk = vc / CG;
        // Output share (DRAM interleaved).
        bool b_done = false;
        // One dfb::output_b chunk if its index and data are both there (block: wait for them); END ends the share.
        auto try_b = [&](bool block) {
            DataflowBuffer out_seq_b_dfb(dfb::out_seq_b);
            DataflowBuffer output_b_dfb(dfb::output_b);
            if (!block && !out_seq_b_dfb.pages_available_at_front(1)) {
                return;
            }
            out_seq_b_dfb.wait_front(1);
            invalidate_l1_cache();
            const uint32_t q = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_seq_b_dfb.get_read_ptr());
            if (q == OUT_SEQ_END) {
                out_seq_b_dfb.pop_front(1);
                b_done = true;
                return;
            }
            if (!block && !output_b_dfb.pages_available_at_front(T)) {
                return;
            }
            out_seq_b_dfb.pop_front(1);
            const uint32_t j = q < K ? first_resident + q : q - K;  // pass-2 order: resident tail, then the head
            const uint32_t rows_left = rows_core - j * CHUNK_HT;
            write_b_chunk(n * HT + row_start + j * CHUNK_HT, rows_left < CHUNK_HT ? rows_left : CHUNK_HT, wt0, w_blk);
        };

        // One loop, one site per NoC pattern (kernel text must fit the kernel-config ring under --dev):
        // steps 0..B-1 are pass 1, step B emits the affine rows (stall shadow of the combine), and steps
        // B+1..B+first_resident re-read the non-resident head for pass 2.
        for (uint32_t step = 0; step <= num_chunks + first_resident; ++step) {
            if (step == num_chunks) {
                build_affine(c_start, 0, 0, vc);
                continue;
            }

            // ---------------- One chunk (nominal T pages) ----------------
            const uint32_t j = step < num_chunks ? step : step - num_chunks - 1;
            const uint32_t row0 = row_start + j * CHUNK_HT;
            const uint32_t rows_left = rows_core - j * CHUNK_HT;
            const uint32_t rows_valid = rows_left < CHUNK_HT ? rows_left : CHUNK_HT;

            if (step == 0) {
                // Pilot source (image row PILOT_ROW of the slice) -> staging; its barrier is the chunk's.
                // TILE: row 0 of faces 0 / 1 of each tile of tile row PILOT_ROW / 32 (64 B reads: bf16 rows 0-1,
                // Float32 row 0), staged 128 B per tile. RM: the slice of stick PILOT_ROW, staged contiguously.
                if constexpr (IS_RM) {
                    noc.async_read(
                        in_acc,
                        CoreLocalMem<uint32_t>(staging),
                        vc * IN_ELEM,
                        {.page_id = n * HW + PILOT_ROW, .offset_bytes = wt0 * TILE_SEGMENT_BYTES},
                        {});
                } else {
                    // Per tile (PILOT_TILE_STAGE): faces 0 / 1 at +0 / +64; bfloat8_b: the exponent section at +128.
                    for (uint32_t wt = 0; wt < w_blk; ++wt) {
                        for (uint32_t f = 0; f < (IN_BFP8 ? 3u : 2u); ++f) {
                            const uint32_t off = f < 2 ? IN_HDR_BYTES + f * IN_FACE_BYTES : 0;
                            noc.async_read(
                                in_acc,
                                CoreLocalMem<uint32_t>(staging + wt * PILOT_TILE_STAGE + f * ROW0_READ_BYTES),
                                ROW0_READ_BYTES,
                                {.page_id = (n * HT + PILOT_ROW / 32) * WT_TOTAL + wt0 + wt, .offset_bytes = off},
                                {});
                        }
                    }
                }
            }

            {
                // Back-pressure: compute has not freed the ring slot yet.
                // Pass-2 re-read: compute may be blocked on dfb::output_b (this RISC's share), so write the share
                // out while the ring has no room for the next chunk.
                if (step > num_chunks) {
                    for (;;) {
                        const bool room = IS_RM ? DataflowBuffer(dfb::input_rm).pages_reservable_at_back(T)
                                                : DataflowBuffer(dfb::input_tiles).pages_reservable_at_back(T) &&
                                                      DataflowBuffer(dfb::input_keep).pages_reservable_at_back(T);
                        if (room) {
                            break;
                        }
                        if (!b_done) {
                            try_b(false);
                        }
                    }
                }
                if constexpr (IS_RM) {
                    DataflowBuffer rm_dfb(dfb::input_rm);
                    rm_dfb.reserve_back(T);
                } else {
                    // Both views must have room: the keep view still holds the resident tail until pass 2.
                    DataflowBuffer x_dfb(dfb::input_tiles);
                    DataflowBuffer input_keep_dfb(dfb::input_keep);
                    x_dfb.reserve_back(T);
                    input_keep_dfb.reserve_back(T);
                }
            }
            const uint32_t chunk_base = IS_RM ? DataflowBuffer(dfb::input_rm).get_write_ptr()
                                              : DataflowBuffer(dfb::input_tiles).get_write_ptr();
            if constexpr (IS_RM) {
                uint32_t page = n * HW + row0 * 32;
                uint32_t dst = chunk_base;
                // The image's last tile row holds HR valid sticks (the sticks after it are the next image's).
                const uint32_t sticks = rows_valid * 32 - (HR != 0 && row0 + rows_valid == HT ? 32 - HR : 0);
                // The slice's valid channels of each stick (a partial last slice ends at the stick's end, C channels).
                const uint32_t seg_bytes = vc * IN_ELEM;
                for (uint32_t s = 0; s < sticks; ++s) {
                    noc.async_read(
                        in_acc,
                        CoreLocalMem<uint32_t>(dst),
                        seg_bytes,
                        {.page_id = page, .offset_bytes = wt0 * TILE_SEGMENT_BYTES},
                        {});
                    ++page;
                    dst += SLICE_BYTES;
                }
            } else {
                for (uint32_t r = 0; r < rows_valid; ++r) {
                    const uint32_t tile0 = (n * HT + row0 + r) * WT_TOTAL + wt0;
                    uint32_t dst = chunk_base + r * W * IN_TILE_BYTES;
                    for (uint32_t wt = 0; wt < w_blk; ++wt) {
                        noc.async_read(
                            in_acc,
                            CoreLocalMem<uint32_t>(dst),
                            in_acc.get_aligned_page_size(),
                            {.page_id = tile0 + wt},
                            {});
                        dst += IN_TILE_BYTES;
                    }
                }
            }

            noc.async_read_barrier();

            if constexpr (HR != 0) {
                if (step == 0) {
                    extract_kv(g_blk);  // before the push: chunk 0 may hold the image's last tile row
                }
                if (step < num_chunks && row0 + rows_valid == HT) {
                    k_fill_last_row(chunk_base, rows_valid - 1, vc, w_blk);
                }
            }

            if constexpr (IS_RM) {
                DataflowBuffer rm_dfb(dfb::input_rm);
                rm_dfb.push_back(T);
            } else {
                DataflowBuffer x_dfb(dfb::input_tiles);
                DataflowBuffer input_keep_dfb(dfb::input_keep);
                x_dfb.push_back(T);
                input_keep_dfb.push_back(T);
            }

            if (step == 0) {
                if constexpr (HR == 0) {
                    extract_kv(g_blk);
                }
                build_shift_rows(0, 0, vc, g_blk, blk);
            }
            if (step == num_chunks - 1) {
                // After the last pass-1 push and the pilot work (which frees the staging): the gamma / beta
                // slices' DRAM reads (one hot bank: every core of a slice reads the same page) land behind the
                // map build instead of in front of the affine build.
                issue_affine_reads(c_start, vc);
                if (blk == 0) {
                    // After the last pass-1 push (compute first reads the map after reducing this chunk). Its zero
                    // fill is NoC writes, so the gamma / beta reads just issued do not hold it. Built over all P
                    // lanes (block-invariant): a partial last slice's pad lanes are zeroed before the collapse.
                    build_map(0, 0, P);
                }
            }
        }
        // The rest of this block's output share: whatever compute packs for this RISC after the last re-read was
        // issued (every chunk of the share when nothing is re-read), up to END.
        while (!b_done) {
            try_b(true);
        }
    }
    noc.async_write_barrier();
}
