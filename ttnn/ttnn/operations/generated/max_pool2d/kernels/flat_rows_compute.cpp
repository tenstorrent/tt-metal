// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d, regime flat_rows: the compute kernel. A row-major sharded input, stride (1, 1), dilation (1, 1), 32
// channels a core (a stick is one tile row of 32 bfloat16: the aligned page).
//
// The cluster's per-call L1 buffer (flat_addr; the host lays it out, `FlatLayout`), in sticks:
//   [0, band_tiles * 32)                 the padded band: band row u at stick u * pitch + left, pitch = W + guard, the
//                                        sticks between two rows -inf (and every row outside the image)
//   flags_off (bytes)                    flag words 16 B apart: C "band cleared" (word 0: NEO 0's packer), R "band
//                                        staged" (the reader threads)
// In the band's flat stick space the pool is shift-invariant: with V[s] = max over a < kh of band[s + a * pitch], the
// cluster's output stick (row i, column j) is max over b < kw of V[i * pitch + j + b]. Unit m of the cluster is the 32
// padded sticks from m * U on, U = 32 - (kw - 1) of them valid outputs:
//   V pass   kh strided tilize unpacks of 32 sticks x 32 channels straight from the band, at sticks m * U + a * pitch
//            (vsh_direct.h, the strided pass's unpack with a row pitch of one stick), folded in DEST with the N-operand
//            SFPU max (sfpu_max_fold.h): the V tile, a stick a tile row;
//   H pass   in place in DEST, in the same section (h_in_dest.h): row r of the tile becomes the maximum of
//            rows r .. r + kw - 1 (the SFPU, a 16-row block transposed in the LREGs);
//   pack     the unit's real row segments straight into the cluster's result shard (pack_rows.h; out_addr:
//            the cluster's first output stick). A unit holds padded sticks [m * U, (m + 1) * U) of the
//            cluster; padded stick i * pitch + x is output row i, column x when x < W_out (result stick i * W_out + x),
//            else a gap between two rows: one, two or three segments of rows a unit, each a row-range pack. Nothing
//            follows the packs: the program ends when every NEO's packer has written (the firmware's tensix_sync).
// NEO t folds units [t * units_per_neo, (t + 1) * units_per_neo) of the cluster: kh operand tiles, one DEST section and
// its segments' packs a unit.
//
// The band's -inf: before anything else NEO 0 fills one DEST tile with -inf (SFPU) and packs it over the band, then
// publishes "band cleared"; the reader stages its rows on top. The compute kernels start well before the data-movement
// kernel, so this costs the call nothing.
//
// Regime neo_staged_band (FLAT_NEO defined): what is resident on the cluster is done before the data-movement kernel
// starts.
//   NEO 0 stages the cluster's own rows: the band rows that lie in the cluster's own shard of the input (neo_rows of
//            them from shard stick neo_src, the first at band stick neo_dst; the host's `flat_neo_run`) are tilize-
//            unpacked from the shard, ceil(W / 32) tiles a row, and packed at the row's band stick, in ascending
//            order. The tile with a row's last sticks holds the next shard row after them (the shard's rows are W
//            sticks apart, the band's W + guard): the guard's rows of the tile are set to -inf in DEST (neo_stage.h);
//            what the tile writes after them is overwritten by the next rows' packs, and is -inf too in the last. A
//            tile whose 32 sticks would pass the shard's end is unpacked as the shard's last 32 sticks instead: a row
//            wider than a tile
//            packs it that much earlier (its own sticks), a narrower one moves the row up in DEST. The -inf tile is
//            packed only over the band outside the rows' packs, first; "band cleared" (flag word 0) then also says
//            that these rows are in the band. The reader stages the other rows only (the halo).
//   pre-fold a unit's operand tiles that hold no stick the reader stages in a row that feeds a real output (the
//            band sticks [early_lo, early_hi) are final once flag word 0 is up) are unpacked and folded while the
//            reader works; the maximum waits in DEST. Then the unpacker waits for the reader threads that stage what
//            the unit needs (wait_lo: the rows before the NEO's, wait_hi: the rows after) and the other operands are
//            folded in. A unit that needs no reader's row is finished without waiting.
//
// No ring (the firmware walks every ring a thread takes part in before the kernel starts): the kernels meet on flag
// words in the buffer that carry the call's epoch (as vrow_in_place's halo flag does).
//
// Raw LLK (helper bypasses, shared with max_pool2d_compute.cpp): the ringless start-up and the buffer descriptors on
// an L1 address (max_pool2d_compute.cpp, VINPLACE: the library's start-up and descriptors take a ring), the strided
// tilize unpack and the pack-untilize issued without their MOPs (vsh_direct.h: the library's tilize addresses whole
// 32-row blocks of a ring), the MOVA2D operand copy (vsh_direct.h), the fp32-compare N-operand SFPU max
// (sfpu_max_fold.h). Of this regime alone: `fr_pack_drain`, a packer-side "everything issued has been written" that
// the RISC can wait for (a SEMPOST behind a stall on the packer, read back by the RISC), so that a flag word the RISC
// stores tells a data-movement thread the band is in L1; the library's semaphore publishes to a compute thread only.
// The H pass on the SFPU in DEST (h_in_dest.h: `sliding_max_rows_tile`; the library has no maximum along a tile's
// rows) instead of kw more operand tiles of a V frame: no V frame, no second unpack, no second DEST section and no
// semaphore between a NEO's packer and unpacker. The row fixes of neo_stage.h (rows of a DEST tile set to -inf or
// moved up: the library writes and moves whole tiles) and a second unpack descriptor, on the input shard.
// The unit's rows packed into the result shard (pack_rows.h: `p2s::pack_rows`, PACR_STRIDE groups of 4 rows under a
// row mask on a strided descriptor; the library's pack-untilize writes whole tiles, 32 sticks from a tile's row 0,
// and has no pack of a row range) instead of a whole-tile pack into an output frame that a reader thread copied out
// segment by segment: no output frame, no "units packed" flag, no pack drain, no copy-out. Each of the three measured
// faster than what it replaces.

#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "api/kernel_thread_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "api/semaphore.h"
#include "internal/local_mem/address_access.h"
#include "internal/tt-2xx/quasar/overlay/overlay_addresses.h"

#define PACK_IN_PLACE 1  // vsh_direct.h: pip_pack_untilize, a pack-untilize at an L1 index of a descriptor
#include "h_in_dest.h"
#include "neo_stage.h"
#include "pack_rows.h"
#include "sfpu_max_fold.h"
#include "vsh_direct.h"

namespace {
constexpr DataFormat fr_fmt = DataFormat::Float16_b;  // the predicate: bfloat16 in and out
constexpr ckernel::TensorShape fr_shape{16, 16, 2, 2};  // 32x32 tiles: face rows, face columns, faces down, faces across
constexpr uint32_t FR_TILE = 32;  // sticks of a tile
constexpr uint32_t FR_SEM = 5;  // a Tensix semaphore of the packer's own (free on Quasar: the LLK names 1, 3, 4 and 7)
// A STALLWAIT on the packer before each change of the strided pack's row mask (pack_rows.h): the packer has drained
// the packs issued under the old mask before the register changes. The simulator is exact without it (the mask changes
// by an instruction of the packer's own stream, as the library's cfg_rmw before a PACR_STRIDE in llk_pack_dummy), and
// a little faster. Kept all the same: a mask that changes under a pack still in flight is not excluded on the part,
// and the simulator cannot show it.
constexpr bool fr_mask_stall = true;
}  // namespace

// compute_kernel_hw_startup with the formats given, not looked up on a ring (max_pool2d_compute.cpp, vip_hw_startup).
ALWI void fr_hw_startup() {
    UNPACK((_llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(fr_fmt, fr_fmt)));
    MATH((llk_math_pack_sync_init()));
    MATH((_llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(fr_fmt, fr_fmt)));
    PACK((_llk_pack_hw_configure_<p_pacr::PACK0, DST_ACCUM_MODE>(DST_ACCUM_MODE ? DataFormat::Float32 : fr_fmt,
                                                                  ckernel::ReluConfig::none())));
    PACK((llk_pack_dest_init()));
#ifdef COMPUTE_SEMAPHORE_MAX
    PACK((ckernel::trisc::t6_semaphore_init(ckernel::trisc::semaphore::PACK_UNPACK, 0, COMPUTE_SEMAPHORE_MAX)));
#endif
}

#ifdef TRISC_MATH
ALWI void fr_datacopy(const uint32_t dst) {
    if constexpr (!UnpackToDestEn) {
        _llk_math_eltwise_unary_datacopy_(dst);
    }
}
#endif

#ifdef TRISC_PACK
// Returns once the packer has written every tile issued so far: a post behind a stall on the packer, seen by the RISC,
// then taken back (and seen gone, so the next drain starts from zero).
inline void fr_pack_drain() {
    ckernel::trisc::t6_semaphore_post<ckernel::p_stall::PACK0>(FR_SEM);
    while (ckernel::semaphore_read(FR_SEM) == 0) {
    }
    ckernel::trisc::t6_semaphore_get<>(FR_SEM);
    while (ckernel::semaphore_read(FR_SEM) != 0) {
    }
}
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t kh = get_arg(args::kernel_h);
    constexpr uint32_t kw = get_arg(args::kernel_w);
    constexpr uint32_t pitch = get_arg(args::pitch);
    constexpr uint32_t U = get_arg(args::unit_sticks);
    constexpr uint32_t band_tiles = get_arg(args::band_tiles);
    constexpr uint32_t W_out = get_arg(args::out_w);
    constexpr uint32_t S = get_arg(args::stick_bytes);
    constexpr uint32_t neo_mask = get_arg(args::neo_mask);
    constexpr uint32_t flags_off = get_arg(args::flags_off);
    constexpr uint32_t group = get_arg(args::fold_group);
    constexpr uint32_t W = get_arg(args::img_w);
    constexpr uint32_t shard_sticks = get_arg(args::shard_sticks);  // of the input's shard (0: not sharded)
    // A band row NEO 0 stages: stage_tiles tiles, the last with last_sticks of the row's sticks.
    constexpr uint32_t stage_tiles = (W + FR_TILE - 1) / FR_TILE;
    constexpr uint32_t last_sticks = W - (stage_tiles - 1) * FR_TILE;
    // The guard past a row's last tile: no row's pack writes it, so the band is cleared whole first.
    constexpr bool clear_whole = last_sticks + (pitch - W) > FR_TILE;
    constexpr uint32_t guard_end = clear_whole ? FR_TILE : last_sticks + (pitch - W);  // of the guard in that tile
    constexpr uint32_t slots = compute_kernel_lib::DEST_AUTO_LIMIT;  // DEST tiles of a section
    static_assert(kh <= 32, "a unit's operands are a 32-bit mask");
    // Operands folded in one SFPU pass beside the running maximum: DEST slot 0 holds the maximum, slots 1.. the pass's.
    constexpr uint32_t chunk =
        group < compute_kernel_lib::DEST_AUTO_LIMIT - 1 ? group : compute_kernel_lib::DEST_AUTO_LIMIT - 1;
    static_assert(chunk >= 1 && chunk <= 3, "the fold takes the maximum and 1..3 operands a pass");
    static_assert(U >= 1 && U + kw - 1 == FR_TILE, "a unit is one V tile");
    static_assert(pitch >= W_out && S == 2 * FR_TILE, "a stick is one tile row of bfloat16");

    const uint32_t buf = get_arg(args::flat_addr);
    const uint32_t epoch = get_arg(args::flat_epoch);
    const uint32_t n_units = get_arg(args::n_units);
    const uint32_t upn = get_arg(args::units_per_neo);
    const uint32_t out_rows = get_arg(args::out_rows);  // the cluster's output rows
    (void)out_rows;
#ifdef FLAT_NEO
    const uint32_t in_addr = get_arg(args::in_addr);
    const uint32_t neo_rows = get_arg(args::neo_rows);
    const uint32_t neo_src = get_arg(args::neo_src);
    const uint32_t neo_dst = get_arg(args::neo_dst);
    const uint32_t early_lo = get_arg(args::early_lo);
    const uint32_t early_hi = get_arg(args::early_hi);
    const uint32_t wait_lo = get_arg(args::wait_lo);
    const uint32_t wait_hi = get_arg(args::wait_hi);
    (void)in_addr;
    (void)wait_lo;
    (void)wait_hi;
#else  // nothing resident is staged by NEO 0: no row of its own, and every operand waits for every reader thread
    constexpr uint32_t neo_rows = 0, neo_src = 0, neo_dst = 0;
#endif
    const uint32_t t = get_my_thread_id();
    const uint32_t m0 = t * upn;  // this NEO's first unit
    const uint32_t units = m0 < n_units ? (n_units - m0 < upn ? n_units - m0 : upn) : 0;
    auto flag = [&](const uint32_t i) __attribute__((always_inline)) -> volatile uint32_t* {
        return reinterpret_cast<volatile uint32_t*>(buf + flags_off + i * 16 + MEM_L1_UNCACHED_BASE);
    };
    (void)flag;
    (void)epoch;
    (void)R;
    (void)neo_mask;

    fr_hw_startup();
#ifdef TRISC_UNPACK
    // One descriptor on the buffer (BFD_ID_UNP0): the band's sticks are indices of it. The tilize's stride registers
    // for a row pitch of one stick (one tile width); its counters walk from zero.
    constexpr uint32_t bfd_u = ckernel::trisc::BFD_ID_UNP0;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(fr_shape, buf >> 4, static_cast<uint32_t>(fr_fmt));
    // And one on the cluster's shard of the input (BFD_ID_UNP1: UNPACKER1 reads no descriptor in this kernel): the rows
    // NEO 0 stages are stick indices of it.
#ifdef FLAT_NEO
    const uint32_t bfd_s = t == 0 ? ckernel::trisc::BFD_ID_UNP1 : bfd_u;
    if (t == 0) {
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(fr_shape, in_addr >> 4, static_cast<uint32_t>(fr_fmt));
    }
#else
    const uint32_t bfd_s = bfd_u;
#endif
    vsh_unpack_tilize_regs(1, fr_shape);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
#endif
    MATH((_configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(fr_fmt, fr_fmt)));
    MATH((_llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, DST_ACCUM_MODE>(
        fr_shape.num_faces_r_dim * fr_shape.num_faces_c_dim * fr_shape.face_r_dim, 1)));
    binary_max_tile_init();
    MATH((vsh_mov_datacopy_init()));  // the operand copy a MOVA2D (vsh_direct.h)
#ifdef TRISC_PACK
    // The packer's one descriptor (BFD_ID_PACK0), first on the buffer: the band's tiles (the -inf fill, NEO 0's staged
    // rows) are stick indices of it. The init programs the untilize's stride registers (sticks one tile wide); the
    // packs are issued without its MOP.
    constexpr uint32_t bfd_p = ckernel::trisc::BFD_ID_PACK0;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(fr_shape, buf >> 4, static_cast<uint32_t>(fr_fmt));
    _llk_pack_untilize_init_<1, 1>(bfd_p, fr_shape);
    _llk_sync_init_(FR_SEM, 2, 0);
    // Then, for the units (after the band's packs), on the result: a strided descriptor (an L1 tile is half a stick),
    // its base p2s::LEAD_STICKS sticks before the cluster's first output stick, so the first group of a segment that
    // starts inside it has an index (pack_rows.h).
    constexpr uint32_t bfd_o = ckernel::trisc::BFD_ID_PACK0;
    const uint32_t out_16B = (get_arg(args::out_addr) - p2s::LEAD_STICKS * S) >> 4;
    p2s::rows_init();
    p2s::Rows rows;
    const bool packs = ((neo_mask >> t) & 1u) != 0;  // a test probe: a NEO whose bit is clear packs none of its units
    // The real row segments of the unit at padded stick s0, each handed to `pack` as (first tile row, rows, first
    // result stick).
    auto unit_segments = [&](const uint32_t s0, auto&& pack) __attribute__((always_inline)) {
        const uint32_t end = s0 + U;
        for (uint32_t s = s0; s < end;) {
            const uint32_t i = s / pitch;
            const uint32_t x = s - i * pitch;
            if (i >= out_rows) {
                break;
            }
            if (x < W_out) {
                uint32_t e = i * pitch + W_out;
                if (e > end) {
                    e = end;
                }
                pack(s - s0, e - s, i * W_out + x);
            }
            s = (i + 1) * pitch;
        }
    };
#endif

    // An operand tile: 32 sticks from stick idx of descriptor bfd -> DEST slot dst.
    auto operand = [&](const uint32_t bfd, const uint32_t idx, const uint32_t dst) __attribute__((always_inline)) {
#ifdef TRISC_UNPACK
        vsh_unpack_tilize<false>(bfd, idx, fr_shape);  // no SrcB clear: the copy is a MOVA2D
#endif
        (void)bfd;
        (void)idx;
        MATH((fr_datacopy(dst)));
    };
#ifdef TRISC_UNPACK
    const uint32_t band = bfd_u, shard = bfd_s;
#else
    const uint32_t band = 0, shard = 0;
#endif
    // DEST slot 0 = the maximum of the unit's operand tiles ord[j], j in [j, end), and of slot 0 where `have` (the
    // unit's operand a is the 32 band sticks from base + a * pitch).
    auto fold = [&](const uint32_t base, const uint32_t* const ord, uint32_t j, const uint32_t end, const bool have)
                    __attribute__((always_inline)) {
        if (!have && j < end) {
            operand(band, base + ord[j] * pitch, 0);
            ++j;
        }
        while (j < end) {
            const uint32_t g = (end - j) < chunk ? (end - j) : chunk;
            for (uint32_t i = 0; i < g; ++i) {
                operand(band, base + ord[j + i] * pitch, 1 + i);
            }
            fold_max_n_tile(0, 1, g, FOLD_ALL_ROWS);
            j += g;
        }
    };

    // 0. The band before the reader's rows, by NEO 0 (one flag word for the others to wait on; the compute kernels start
    // long before the data-movement kernel): -inf wherever no row of its own is packed, then the cluster's own rows.
    // A DEST slot the SFPU writes must hold a tile the FPU wrote in this section, so one tile is unpacked first for the
    // -inf tile (any 32 sticks of the buffer: every row of it is overwritten by the fill).
    if (t == 0) {
        const uint32_t n_stage = neo_rows * stage_tiles;
        const uint32_t band_end = band_tiles * FR_TILE;
        // Staged tile j: 32 sticks of the shard from stick src to band stick dst; in DEST its rows are first moved up
        // by `up` (a tile unpacked as the shard's last 32 sticks), then -inf from row last_sticks on where `tail`.
        struct Staged {
            uint32_t src, dst, up;
            bool tail;
        };
        auto staged = [&](const uint32_t j) __attribute__((always_inline)) -> Staged {
            const uint32_t row = j / stage_tiles, k = j - row * stage_tiles;
            Staged st{neo_src + row * W + k * FR_TILE, neo_dst + row * pitch + k * FR_TILE, 0,
                      last_sticks < FR_TILE && k == stage_tiles - 1};
            if (st.src + FR_TILE > shard_sticks) {  // the shard's last 32 sticks instead
                const uint32_t over = st.src + FR_TILE - shard_sticks;
                st.src -= over;
                if constexpr (stage_tiles > 1) {  // the row's own sticks before them: packed that much earlier
                    st.dst -= over;
                    st.tail = false;
                } else {
                    st.up = over;
                }
            }
            return st;
        };
        // The band sticks the rows' packs write: [neo_dst, row_end).
        const uint32_t row_end = n_stage == 0 ? neo_dst : staged(n_stage - 1).dst + FR_TILE;
        uint32_t j = 0;
        bool first = true;
        do {
            const uint32_t s0 = first ? 1 : 0;
            const uint32_t n = (n_stage - j) < (slots - s0) ? (n_stage - j) : (slots - s0);
            tile_regs_acquire();
            if (first) {
                operand(band, 0, 0);
                vsh_fill_neg_inf_tile(0);
            }
            for (uint32_t i = 0; i < n; ++i) {
                const Staged st = staged(j + i);
                operand(shard, st.src, s0 + i);
                if (st.up != 0) {
                    nsb_shift_rows_up<last_sticks>(s0 + i, st.up);
                }
                if (st.tail) {  // the row's guard; in the last tile staged, every row after the row's sticks
                    if (j + i + 1 == n_stage) {
                        nsb_neg_inf_rows<last_sticks, FR_TILE>(s0 + i);
                    } else {
                        nsb_neg_inf_rows<last_sticks, guard_end>(s0 + i);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
#ifdef TRISC_PACK
            if (first) {
                if (clear_whole || n_stage == 0) {
                    for (uint32_t i = 0; i < band_tiles; ++i) {
                        pip_pack_untilize<1>(bfd_p, fr_shape, i * FR_TILE, 0);
                    }
                } else {
                    // [0, neo_dst) and [row_end, band_end), the last tile of each drawn back to end with it (where it
                    // then overlaps a row's pack, that pack comes after).
                    for (uint32_t s = 0; s < neo_dst; s += FR_TILE) {
                        pip_pack_untilize<1>(bfd_p, fr_shape, (s + FR_TILE > neo_dst && neo_dst >= FR_TILE) ? neo_dst - FR_TILE : s, 0);
                    }
                    for (uint32_t s = row_end; s < band_end; s += FR_TILE) {
                        pip_pack_untilize<1>(bfd_p, fr_shape, s + FR_TILE > band_end ? band_end - FR_TILE : s, 0);
                    }
                }
            }
            for (uint32_t i = 0; i < n; ++i) {
                pip_pack_untilize<1>(bfd_p, fr_shape, staged(j + i).dst, s0 + i);
            }
#endif
            tile_regs_release();
            j += n;
            first = false;
        } while (j < n_stage);
        (void)row_end;
        (void)band_end;
#ifdef TRISC_PACK
        fr_pack_drain();
        *flag(0) = epoch;
#endif
    }
#ifdef TRISC_PACK
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0, ckernel::trisc::L1AccessMode::Strided>(
        fr_shape, out_16B, static_cast<uint32_t>(fr_fmt));
#endif

    // The warm pass of a NEO that waits for every reader thread (no FLAT_NEO): pass -1 runs unit 0's code once on
    // whatever the band holds while the reader stages it, and its packs write sticks the real unit 0 writes again, so
    // the real units find their instructions in the threads' instruction caches (a cache line of code a TRISC runs for
    // the first time costs it a miss). Under FLAT_NEO the pre-fold is what a NEO does while the reader works.
#ifdef FLAT_NEO
    constexpr int32_t first_pass = 0;
#else
    constexpr int32_t first_pass = -1;
#endif
    for (int32_t pass = units != 0 ? first_pass : 0; pass < static_cast<int32_t>(units); ++pass) {
        const uint32_t k = pass < 0 ? 0 : static_cast<uint32_t>(pass);
        const uint32_t base = (m0 + k) * U;
        // The unit's operands in the order they are folded: first the ones that are final before the reader has staged
        // anything, then the ones that hold a reader's stick. The unit's real outputs are its padded sticks
        // [first, last] (padded stick i * pitch + x is output row i, column x < W_out); they are fed by the V rows
        // from first to last + kw - 1, which operand a holds as band sticks [first + a * pitch, last + kw + a * pitch).
        uint32_t ord[kh];
#ifndef FLAT_NEO
        constexpr uint32_t early = 0, wait = (1u << R) - 1;
        for (uint32_t a = 0; a < kh; ++a) {
            ord[a] = a;
        }
#else
        uint32_t early = 0, late = 0, wait = 0;
        {
            const uint32_t end = base + U - 1;
            uint32_t i = base / pitch;
            const uint32_t first = base - i * pitch < W_out ? base : (i + 1) * pitch;
            i = end / pitch;
            uint32_t last = end - i * pitch < W_out ? end : i * pitch + W_out - 1;
            if (i >= out_rows) {
                last = (out_rows - 1) * pitch + W_out - 1;
            }
            if (first <= last) {  // (a unit of no real output waits for nothing)
                for (uint32_t a = 0; a < kh; ++a) {
                    const uint32_t lo = first + a * pitch, hi = last + kw + a * pitch;
                    if (lo < early_lo) {
                        late |= 1u << a;
                        wait |= wait_lo;
                    }
                    if (hi > early_hi) {
                        late |= 1u << a;
                        wait |= wait_hi;
                    }
                }
            }
            for (uint32_t a = 0; a < kh; ++a) {
                if (((late >> a) & 1u) == 0) {
                    ord[early++] = a;
                }
            }
            uint32_t n = early;
            for (uint32_t a = 0; a < kh; ++a) {
                if (((late >> a) & 1u) != 0) {
                    ord[n++] = a;
                }
            }
        }
#endif
        tile_regs_acquire();
#if defined(TRISC_UNPACK) && defined(FLAT_NEO)
        if (k == 0) {  // the band holds its -inf and the cluster's own rows
            while (*flag(0) != epoch) {
            }
        }
#endif
        fold(base, ord, 0, early, false);
#ifdef TRISC_UNPACK
#ifdef FLAT_NEO
        constexpr bool poll = true;  // the reader threads that stage a row this unit needs
#else
        const bool poll = pass == 0;  // every reader thread, once: the band is staged
#endif
        if (poll) {
            for (uint32_t r = 0; r < R; ++r) {
                if (((wait >> r) & 1u) != 0) {
                    while (*flag(C + r) != epoch) {
                    }
                }
            }
        }
#endif
        (void)wait;
        fold(base, ord, early, kh, early != 0);  // DEST slot 0 = the V tile of unit k
        sliding_max_rows_tile<kw>(0);            // its rows r < U = the unit's output sticks
        tile_regs_commit();
        tile_regs_wait();
#ifdef TRISC_PACK
        if (packs) {
            // The groups of 4 rows a segment covers in part first (one change of the row mask a distinct mask: the
            // first finds the packer idle), then every segment's whole groups (the change back to no mask waits for
            // the few packs before it). The other order measured the same.
            const uint32_t s0 = (m0 + k) * U;
            p2s::rows_source(rows, 0);
            unit_segments(s0, [&](const uint32_t r0, const uint32_t n, const uint32_t stick) __attribute__((always_inline)) {
                p2s::pack_rows<2, fr_mask_stall>(rows, bfd_o, r0, n, stick);
            });
            unit_segments(s0, [&](const uint32_t r0, const uint32_t n, const uint32_t stick) __attribute__((always_inline)) {
                p2s::pack_rows<1, fr_mask_stall>(rows, bfd_o, r0, n, stick);
            });
        }
#endif
        tile_regs_release();
    }
}
