// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold compute: one NEO of C, regimes TripleTranspose, ContiguousStripe, LocalStripes and LocalStripes+OwnerPacks.
// Each NEO sees its own slice of every STRIDED ring, so the kernel is the single-threaded one over this NEO's units;
// the dealing lives in the reader, the writer and the host split. Every NEO runs `rounds` units, each with nominal
// counts.
//
// Every unpack of this kernel goes straight to DEST (UnpackToDestEn: on Quasar one ring marked UnpackToDest makes it
// kernel-wide, and a section may not mix to-DEST and SrcA unpacks), and every transpose is the math engine's in-DEST
// transpose (llk_math_transpose_dest: MOVD2B with transpose + MOVB2D). A stage is one pass a tile:
//
//     unpack-tilize the row-major block straight into DEST -> transpose in DEST -> pack (untilize) out of DEST
//
// Per unit, per real channel c (the reads of channel c + 1 overlap the regroup of channel c):
//   stage A  channel_to_xrows   the stripe entry (32 y-rows) tilized into DEST, transposed, pack-untilized as x-rows
//                               of 32 y:                                                            cb_x_rows
//              TripleTranspose   stripe in padded x (stripe_tiles = jbt * sw tiles): one X_c entry per j-tile (its sw
//                                tiles stacked, 32 * sw x-rows)
//              ContiguousStripe  stripe in input x (W / 32 tiles at the input's own row pitch): ONE X_c entry for the
//                                channel (jbt * sw * 32 x-rows), the transposed tiles packed at x-row offset `left`, so
//                                X_c row x is padded column x. pack_untilize_dest<1, 1>'s block_c_index is the L1
//                                offset in rows of 32 elements on Quasar (llk_pack_untilize_api.h: l1_tile_idx = base
//                                + rt * 32 + block_c_index). The pad x-rows [0, left) and [left + W, ...) are written
//                                once, at kernel start (below), and never again: the data packs cover [left, left + W).
//              LocalStripes      ContiguousStripe's, except a stripe whose Y_valid rows are all data rows, all in this
//                                core's input shard (pages [shard_first, shard_first + shard_pages), runtime args) with
//                                its 32-row tile window inside the shard's allocation: tilized straight from the shard
//                                (cb_in_shard, a DFB borrowed from the input; its L1 row from the shard base is
//                                (first page - shard_first) * W / 32, the page pitch being the stripe pitch). Those
//                                channels run FIRST (nothing to wait for), then the ring's entries in the reader's
//                                order: a token (no data) for each in-place channel, waited for and popped behind a
//                                dummy unpack (TEN-4746), then the copied stripes. X_c entries are pushed in that
//                                order; stage B reads channel ch at slot_of[ch].
//              LocalStripes+OwnerPacks (CT arg `owner`): LocalStripes, with stage C in faces mode
//                               taking the j-tiles in PAIRS (2q, 2q + 1; the j-tiles run in descending order) and
//                               packing every result row-group of a pair that lies in this core's OWN output shard
//                               straight into the shard (fold_owner_rule.h): slice k of j-tile 2q into DEST 2d, of
//                               2q + 1 into 2d + 1, a pair transpose (faces moved between the two tiles, within-face
//                               transposed) makes DEST 2d + h row-group 2k + h of the pair: 64 consecutive result rows,
//                               one whole-tile pack through the row-group's buffer descriptor (programmed a unit at
//                               the result buffer's address + its first row). Those rows cross no NoC. Every other
//                               row-group of the pair (outside the shard, or a partial pair whose 13 garbage rows would
//                               land on another unit's rows) is packed as a whole tile into a cb_out entry (two entries
//                               a pair: row-groups 0..K-1, K..2K-1), and the writer writes its valid rows in one write.
//                               The sections holding such row-groups run first and the entries are pushed after the
//                               last of them. With W = C an entry pair is reserved only when the pair has such a row-
//                               group (the writer skips the same ones). On ResNet-50's stem at batch 16 the busiest
//                               hart issues 15 NoC transfers where LocalStripes issues 65.
// After the unit's last channel (the unit's C_real X_c entries / C_real * jbt X_c entries are held), the j-tiles in
// groups of D = b_depth (cb_b_rows holds D B blocks a NEO): stage B of the group's j-tiles, then stage C of the same
// j-tiles, each stage's unpack and pack inits once a group (B0 B1 C0 C1 B2 B3 C2 C3 for four j-tiles: 4 stage
// switches fewer than B0 C0 B1 C1 ...):
//   stage B  assemble_b_block   for every real channel ch and stride column a: the X_c rows of jt read as rows of
//                               sw * 32 (tile a holds x-rows j * sw + a, [j x y]) tilized into DEST at a * C_real + ch
//                               (stride column major; unpacked channel by channel, one row write a channel), transposed
//                               to [y x j]; the C_real tiles of one stride column pack-untilized as ONE block into the
//                               B block at tile columns a * Cp + c_front ... + C_real - 1. The padded-channel
//                               columns of each B slot are written once, at kernel start.
//   stage C  gather_output_rows the B block read as rows of 32 is row f = (y * sw + a) * Cp + c = i_local * C' +
//                               (b * sw + a) * Cp + c, the flat index of a result row: slice k (32 rows f) tilized into
//                               DEST, transposed -> [j x f], packed:
//              faces (C' = 16)  one cb_out entry a j-tile (K tiles). The transpose is within the faces only (no face
//                               swap), so tile k holds faces (i_local 2k: j 0-15, j 16-31), then (2k + 1: j 0-15,
//                               16-31): each i_local is one 1-KiB run of 32 consecutive result rows. Whole-tile packs
//                               at tile index cursor * K + k through a ring-base tile buffer descriptor.
//              rows  (C' % 32)  one entry per i_local: its m = C' / 32 tiles side by side (pack-untilize)
//              wide  (else)     one entry: the K tiles side by side, a result row per C' run (pack-untilize)
//
// Zeros: the NEO makes its zero tile itself, in DEST (SFPU stores of +0.0), so it waits for no
// data-movement hart and no ring holds a zero tile. At kernel start, before its first stripe, it reserves every X_c
// slot (ContiguousStripe) and every B slot of its rings and packs their zeros: the pad x-rows of each X_c slot and the
// padded-channel columns of each B slot, one section each, while the data-movement harts are still starting. A slot's
// zeros are never overwritten (the data packs do not reach them), so the slot is reused by later rounds as it is.
//
// Raw LLK, and why (what each bypass of a helper buys):
//   - tilize straight into DEST at a chosen DEST index, several tiles a DEST section, from any entry / row of a ring
//     (_llk_unpack_tilize_to_dest_set_src_offset_, _llk_unpack_tilize_to_dest_): the tilize helper and tilize_block
//     put every tile in its own DEST section and pack it to a ring (llk_unpack_tilize_api.h, tilize.h), the extra
//     pass this kernel removes; neither takes a DEST index nor a row of a held entry.
//   - the section handshake written per thread (math acquires the section and lends it to the unpacker,
//     _llk_tile_regs_borrow_ / _llk_tile_regs_return_, then transposes and commits; tile_regs_wait /
//     tile_regs_release): the unpacker's dummy SrcB valids that the transposes stall on must follow the return of the
//     loan (two SrcB banks; math transposes only after the return), which transpose_dest, posting one valid a tile
//     inside the caller's section, cannot order for a section of several tiles.
//   - faces-mode packs (program_bfd + _llk_pack_init_ / _llk_pack_): pack_tile's index counts single-tile
//     entries, so tile k of a K-tile entry on a STRIDED ring is out of its reach. One entry a j-tile, written as
//     1-KiB runs (the face order restored on the way into DEST), is what keeps the writer's transfers few.
//   - the zero tile (zero_fill_tile: SFPLOADI of +0.0, then SFPSTORE in FP16B over the tile's faces, through the
//     library's own face walk _llk_math_eltwise_unary_sfpu_params_ and fill_tile_init): fill_tile stores in the DEFAULT
//     format, which is the format of the last write into DEST, and at kernel start nothing has written DEST, so the
//     simulator stops (UnsupportedFunctionality: sfpu_dest_mode: fmt=255). The zeros are made here and packed before
//     the first stripe, while the NEO would otherwise wait.
//   - LocalStripes' unpacker aimed at the input shard (shard_view: the descriptor at the shard base):
//     llk_unpack_tilize_init programs the descriptor at this thread's view of the ring, and no init takes a base
//     address; binding cb_in_shard ALL instead (every view at the base) is slower.
//   - the unpacker retargeted at a stage switch, not re-initialized: the engine's one descriptor (BFD_ID_UNP0)
//     re-programmed with the stage's ring (program_bfd); each tile one UNPACR_TILIZE, the word
//     _llk_unpack_tilize_to_dest_init_'s MOP holds for block_ct_dim 1; the row stride written by RMWCIB behind the
//     drain the stage's first source-offset write already waits for. Every stage runs the same tilize and differs
//     only in descriptor and full_ct_dim. llk_unpack_tilize_init also rewrites the strides and re-programs the MOP
//     behind a mop_sync at every switch, and no init takes a stride alone.
//   - packing into an entry ahead of the write cursor (entry_ahead: k * stride_size_tiles entries on a STRIDED ring):
//     no pack helper addresses an entry other than the one at the cursor; the zeros of every slot are packed at start.
//   - OwnerPacks: the pair transpose moves faces into the other DEST
//     tile of the pair (llk_math_transpose_dest's own face reads and writes, _llk_math_transpose_dest_emit_face_read_ /
//     _write_, at other DEST rows, in a replay buffer): no transpose init moves a face into another tile. The packs
//     into the own shard go through the packer's one descriptor (BFD_ID_PACK0) programmed at the result buffer's
//     address + the row-group's row (program_bfd) and PACR0_TILE_INC with the pair's tile index: no pack init takes an
//     L1 address and a row offset. A row-group's 64 rows start at no multiple of a tile from the shard's base, so the
//     descriptor is re-programmed whenever the next pack goes to another row-group or to cb_out (PackTarget).
//   - stage B's packs as blocks: the C_real tiles of a stride column go to
//     tile columns a * Cp + c_front .. + C_real - 1 in one untilize MOP run (_llk_pack_untilize_ at the block's L1 tile
//     index, the entry base read once an entry; init: _llk_pack_untilize_init_'s non-strided body). pack_untilize_dest
//     puts a block at block_c_index * block_ct_dim, and a * Cp + c_front is not a multiple of C_real; its init asserts
//     full_ct_dim % block_ct_dim == 0 (only that column's guard: the strides are full_ct_dim's, the MOP block_ct_dim
//     tiles). A block a stride column is faster than the helper a tile, than the raw call a tile with the base
//     hoisted, and than a Cp-wide helper block with math-made zero tiles (its zero fills and two extra packs).
//   - pad rows zeroed in DEST:
//     LocalStripes reads a stripe with pad rows in place, its 32-row window starting at its first pad row (the shard
//     descriptor programmed pad_margin rows below the shard base: L1 below the input, read and never kept), and the
//     math thread clears the pad rows of each tilized tile before the transpose (zero_pad_rows_transpose:
//     _set_dst_write_addr_ + TT_ZEROACC CLR_SPECIFIC of one DEST row, two a tile row). No helper zeroes chosen rows of
//     a DEST tile; the alternative, the packer's edge masks, needs config words the simulator cannot read.
// bfloat16 through a 16-bit DEST with datacopy-only moves (unpack to DEST, MOVD2B / MOVB2D) is bit-exact.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_unary/fill.h"
#ifdef TRISC_MATH
#include "sfpi_constants.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "fold_owner_rule.h"
#ifdef TRISC_UNPACK
#include "llk_unpack_A_api.h"
#include "llk_unpack_tilize_api.h"
#endif

namespace {
constexpr uint32_t OUT_FACES = 0;
constexpr uint32_t OUT_ROWS = 1;
constexpr uint32_t OUT_WIDE = 2;
constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
// The largest divisor of n that is at most cap (1 at least): stage B's block width.
constexpr uint32_t largest_divisor_le(uint32_t n, uint32_t cap) {
    for (uint32_t d = cap < n ? cap : n; d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}
// A DFB binding the program may leave out (dfb::get_token_if_present): whether it is bound, and its operand id.
template <typename T>
constexpr bool is_bound(const T* token) { return token != nullptr; }
template <typename T>
constexpr uint32_t operand_or_zero(const T* token) { return token != nullptr ? static_cast<uint32_t>(*token) : 0u; }

#ifdef TRISC_UNPACK
// The L1 index (rows one tile wide: 64 B in bfloat16) of entry k ahead of the read cursor of `operand` (a STRIDED
// ring: this thread's next entries are stride_size_tiles entries apart).
inline uint32_t entry_row(uint32_t operand, uint32_t k) {
    const uint32_t id = get_operand_id(operand);
    const ckernel::TensorShape shape = get_operand_tensor_shape(id);
    const LocalDFBInterface& d = get_local_dfb_interface(id);
    const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[id], ckernel::trisc::FACE_C_DIM) >> 4;
    const uint32_t per_entry = d.entry_size / (face_row_16B * shape.num_faces_c_dim);
    return (d.tc_slots[d.tc_idx].rd_entry_idx + k * d.stride_size_tiles) * per_entry;
}

// The unpacker's target. A stage switch re-programs the engine's one buffer descriptor (BFD_ID_UNP0) with the stage's
// ring and asks for the stage's row stride (`stride_want`), which the stage's first row writes behind the drain its
// source-offset write already waits for. A local of kernel_main, not a global: the cluster's NEOs share the binary's
// globals.
struct UnpackTarget {
    uint32_t stride_cur = 0;
    uint32_t stride_want = 0;
};

// What a stage's descriptor is programmed from: the ring's (or the shard's) tile shape, L1 base and format.
struct UnpackView {
    ckernel::TensorShape shape{};
    uint32_t base_16B = 0;
    uint32_t fmt = 0;
};

// `operand`'s ring, as llk_unpack_tilize_init programs its descriptor.
inline UnpackView ring_view(uint32_t operand) {
    const uint32_t id = get_operand_id(operand);
    return {
        get_operand_tensor_shape(id),
        get_local_dfb_interface(id).tc_slots[0].base_addr,
        static_cast<uint32_t>(unpack_src_format[id])};
}

// A stage switch: the descriptor re-programmed with the stage's view (TTSync orders the store after the unpacks still
// reading the previous one) and the stage's row stride (rows `full_ct_dim` tiles wide).
inline void select_target(UnpackTarget& u, const UnpackView& v, uint32_t full_ct_dim, uint32_t num_faces_c_dim) {
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(v.shape, v.base_16B, v.fmt);
    u.stride_want = full_ct_dim * num_faces_c_dim;
}

// The word the init's MOP holds for block_ct_dim 1 (_llk_unpack_tilize_to_dest_mop_config_: one inner and one outer
// iteration run only the last-outer-loop instruction, the counter-resetting UNPACR_TILIZE).
constexpr uint32_t TILIZE_INSN = TT_OP_UNPACR_TILIZE(
    0, 1 /*Cntr_Reset_Mask*/, 0, 0, p_unpacr::UNP_DEST, ckernel::trisc::BFD_ID_UNP0, 0 /*no dvalid*/);

// The row of tiles at L1 row `l1_row` of the target ring (_llk_unpack_tilize_to_dest_set_src_offset_, with the stage's
// row stride written first when it changed, behind the same drain).
inline void set_row(UnpackTarget& u, uint32_t operand, uint32_t l1_row) {
    const ckernel::TensorShape shape = get_operand_tensor_shape(get_operand_id(operand));
    _llk_stall_cfg_on_<p_stall::UNPACK0>();
    if (u.stride_want != u.stride_cur) {
        cfg_rmw(THCON_UNPACKER0_REG2_UNPACK_STRIDE_OFFSET_0_RMW, u.stride_want);
        u.stride_cur = u.stride_want;
    }
    cfg_rmw(THCON_UNPACKER0_REG0_TILIZE_SRC_ADDR_OFFSET_RMW, l1_row * shape.num_faces_c_dim);
}

// One tile: column `col` of the current row into DEST tile d (_llk_unpack_tilize_to_dest_ without the MOP).
inline void tile(const UnpackTarget&, uint32_t col, uint32_t d) {
    _llk_unpack_tilize_to_dest_set_counters_(col, d);
    TT_INSN(TILIZE_INSN);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0);
}

// Tilize n tiles of the row of tiles that starts at L1 row `l1_row`, columns col0..col0+n-1, into DEST d0..d0+n-1.
inline void tilize_to_dest(
    UnpackTarget& u, uint32_t operand, uint32_t l1_row, uint32_t col0, uint32_t n, uint32_t d0) {
    set_row(u, operand, l1_row);
    for (uint32_t t = 0; t < n; ++t) {
        tile(u, col0 + t, d0 + t);
    }
}

// LocalStripes: this core's input shard base, for the unpacker's tilize of a stripe in place. cb_in_shard is a DFB
// borrowed from the input tensor parameter: a STRIDED ring of this kernel's own that nobody pushes or pops, so NEO t's
// view of it starts t entries past the shard base (a STRIDED consumer's tile counter is based entry_size further per
// consumer). Its buffer descriptor is programmed at the shard base itself, where llk_unpack_tilize_init would program
// it at the view's base. Raw LLK (program_bfd) because no init takes a base address; a DFB bound ALL (every view at
// the shard base) is slower (its DM-side binding).
inline UnpackView shard_view(uint32_t in_shard, uint32_t thread, uint32_t margin_16B) {
    const uint32_t id = get_operand_id(in_shard);
    const LocalDFBInterface& d = get_local_dfb_interface(id);
    // margin_16B below the shard base, where a padded stripe's window may start (pad rows in place)
    const uint32_t base_16B = d.tc_slots[0].base_addr - thread * d.entry_size - margin_16B;  // all in 16-B units
    return {get_operand_tensor_shape(id), base_16B, static_cast<uint32_t>(unpack_src_format[id])};
}
#endif

#ifdef TRISC_PACK
// pack_untilize_dest's block_c_index (rows one tile wide, block_ct_dim = 1) of entry k ahead of the write cursor of
// `pack_output`, a STRIDED ring: this thread's next entries are stride_size_tiles entries apart. Used at kernel start
// only, where the cursor is this thread's first entry and k < its entries a lap, so no wrap.
inline uint32_t entry_ahead(uint32_t pack_output, uint32_t k) {
    const uint32_t id = get_output_id(pack_output);
    const LocalDFBInterface& d = get_local_dfb_interface(id);
    const ckernel::TensorShape shape = get_output_tensor_shape(id);
    const uint32_t face_row_16B = SCALE_DATUM_SIZE(pack_dst_format[id], ckernel::trisc::FACE_C_DIM) >> 4;
    return k * d.stride_size_tiles * (d.entry_size / (face_row_16B * shape.num_faces_c_dim));
}

// Stage B: llk_pack_untilize_init<PB, FULL> for 32x32 tiles (_llk_pack_untilize_init_'s
// non-strided path) without its FULL % PB == 0 assert, which guards only the helper's block_c_index * block_ct_dim
// column: the strides are FULL's, the MOP PB tiles wide.
template <uint32_t PB, uint32_t FULL>
inline void b_block_pack_init(uint32_t pack_output) {
    const uint32_t id = get_output_id(pack_output);
    const ckernel::TensorShape shape = get_output_tensor_shape(id);
    llk_pack_program_bfd(id);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    ckernel::pack::pack_untilize_stride_cfg_u pk_cfg = {};
    pk_cfg.f.src_z_stride = shape.total_num_faces() * shape.face_r_dim;
    pk_cfg.f.dst_z_stride = shape.num_faces_c_dim;
    pk_cfg.f.stride_offset_0 = shape.num_faces_c_dim * FULL;
    cfg[THCON_PACKER0_REG1_PACK_UNTILIZE_SRC_Z_STRIDE_ADDR32] = pk_cfg.val[0];
    cfg[THCON_PACKER0_REG1_PACK_STRIDE_OFFSET_0_ADDR32] = pk_cfg.val[1];
    _llk_pack_untilize_mop_config_<PB>(ckernel::trisc::BFD_ID_PACK0);
}

// llk_pack_untilize's base_l1 (rows one tile wide) of the entry at `pack_output`'s write cursor.
inline uint32_t entry_cursor_base(uint32_t pack_output) {
    const uint32_t id = get_output_id(pack_output);
    const LocalDFBInterface& d = get_local_dfb_interface(id);
    const ckernel::TensorShape shape = get_output_tensor_shape(id);
    const uint32_t face_row_16B = SCALE_DATUM_SIZE(pack_dst_format[id], ckernel::trisc::FACE_C_DIM) >> 4;
    return d.tc_slots[d.tc_idx].wr_entry_idx * (d.entry_size / (face_row_16B * shape.num_faces_c_dim));
}

// Stage B: one untilize block (PB tiles, b_block_pack_init's MOP) from DEST d at L1 tile index l1: llk_pack_untilize's
// body for one block row, with the entry base and the shape read once an entry by the caller.
inline void b_block_pack(const ckernel::TensorShape& shape, uint32_t d, uint32_t l1) {
    LLK_TDMA_GUARD_NOTE_TDMA(dfb::b_rows);
    _llk_pack_untilize_(d, l1, shape);
}

// Faces mode: a buffer descriptor of one 32x32 tile at the ring's base, so the packer's L1 index counts tiles from
// the base across entries of K tiles (pack_tile counts single-tile entries).
constexpr ckernel::TensorShape OUT_TILE_SHAPE{16, 16, 2, 2};

inline void out_pack_init(uint32_t pack_output) {
    const uint8_t output_id = static_cast<uint8_t>(get_output_id(pack_output));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        OUT_TILE_SHAPE,
        get_local_dfb_interface(output_id).tc_slots[0].base_addr,
        static_cast<uint32_t>(pack_dst_format[output_id]));
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, OUT_TILE_SHAPE, 1);
}

// The tile index (from the ring's base) of the first tile of the entry being written: the write cursor counts
// entries of `tiles` tiles.
inline uint32_t out_entry_tile0(uint32_t pack_output, uint32_t tile_units) {
    const uint8_t output_id = static_cast<uint8_t>(get_output_id(pack_output));
    const LocalDFBInterface& intf = get_local_dfb_interface(output_id);
    return static_cast<uint32_t>(intf.tc_slots[intf.tc_idx].wr_entry_idx) * (intf.entry_size / tile_units);
}

inline void out_pack(uint32_t dest_index, uint32_t l1_index) {
    LLK_TDMA_GUARD_NOTE_TDMA(dfb::out);
    _llk_pack_(dest_index, l1_index, OUT_TILE_SHAPE);
}

// OwnerPacks: what the packer's one descriptor (BFD_ID_PACK0) points at: cb_out's base (OUT_TARGET) or row-group il's
// place in the own shard (il). The descriptor is re-programmed only when the next pack names another target; TTSync
// orders the store after the packs still reading the previous one. A local of kernel_main: the NEOs share globals.
constexpr uint32_t OUT_TARGET = 0xffffffffu;
constexpr uint32_t NO_TARGET = 0xfffffffeu;  // the descriptor holds something else: re-program at the next pack
struct PackTarget {
    uint32_t cur = NO_TARGET;
    uint32_t fmt = 0;
    uint32_t out_base_16B = 0;       // cb_out's base
    uint32_t row_base_16B[16] = {};  // row-group il's place in the own shard
};

inline void pack_target_set(PackTarget& p, uint32_t target) {
    if (p.cur != target) {
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            OUT_TILE_SHAPE, target == OUT_TARGET ? p.out_base_16B : p.row_base_16B[target], p.fmt);
        p.cur = target;
    }
}

// OwnerPacks, at stage C's switch: the descriptor at cb_out's base (a whole-tile descriptor: its tile index counts
// 2-KiB tiles across entries), the pack counters at zero.
inline void owner_pack_init(PackTarget& p, uint32_t pack_output) {
    const uint32_t oid = get_output_id(pack_output);
    p.fmt = static_cast<uint32_t>(pack_dst_format[oid]);
    p.out_base_16B = get_local_dfb_interface(oid).tc_slots[0].base_addr;
    p.cur = NO_TARGET;  // stage B's pack init programmed the descriptor since
    pack_target_set(p, OUT_TARGET);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
}

// OwnerPacks, at a unit: the places of its row-groups, il at the own shard's row rel0 + il * W' (a 32x32 tile, 2 KiB
// = 64 result rows: pair q is tile q). The shard's address is a runtime arg (the result buffer's L1 address, the same
// on every core of a height-sharded result), not a borrowed ring: a ring bound on the compute kernel delays its unpack
// and pack threads' start.
inline void pair_desc_init(PackTarget& p, uint32_t base_16B, uint32_t rel0, uint32_t out_w, uint32_t n_il) {
    for (uint32_t il = 0; il < n_il; ++il) {
        p.row_base_16B[il] = base_16B + 2 * (rel0 + il * out_w);
    }
    p.cur = NO_TARGET;
}

// OwnerPacks: DEST tile t (row-group il of pair q) into the own shard, one whole-tile pack.
inline void pack_pair_shard(PackTarget& p, uint32_t t, uint32_t il, uint32_t q) {
    pack_target_set(p, il);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, t);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, q);
    TT_INSN(TT_OP_PACR0_TILE_INC(1, 0, ckernel::trisc::BFD_ID_PACK0, 0));
}

// The tile index (2 KiB, from cb_out's base) of the first tile of this thread's entry k ahead of the write cursor (no
// wrap: the entries come in pairs from an even cursor).
inline uint32_t out_entry_tile_ahead(uint32_t pack_output, uint32_t k, uint32_t tile_units) {
    const LocalDFBInterface& intf = get_local_dfb_interface(get_output_id(pack_output));
    return (static_cast<uint32_t>(intf.tc_slots[intf.tc_idx].wr_entry_idx) + k * intf.stride_size_tiles) *
           (intf.entry_size / tile_units);
}

// OwnerPacks: DEST tile t into cb_out at tile index l1 (the whole-tile descriptor at cb_out's base).
inline void pack_pair_out(PackTarget& p, uint32_t t, uint32_t l1) {
    LLK_TDMA_GUARD_NOTE_TDMA(dfb::out);
    pack_target_set(p, OUT_TARGET);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, t);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, l1);
    TT_INSN(TT_OP_PACR0_TILE_INC(1, 0, ckernel::trisc::BFD_ID_PACK0, 0));
}
#endif

// One DEST section. Math owns it and lends it to the unpacker for the tilizes. Unpack side: open (the loan: math's
// section), then close: return the loan, and only then the n dummy SrcB valids its n transposes stall on (two SrcB
// banks: posted inside the loan, a third valid would wait for a transpose that waits for the return).
ALWI void unpack_open() { UNPACK((_llk_tile_regs_borrow_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>())); }
ALWI void unpack_close(uint32_t n_transposed) {
    UNPACK((_llk_tile_regs_return_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>()));
    for (uint32_t i = 0; i < n_transposed; ++i) {
        UNPACK((llk_unpack_set_srcb_dummy_valid()));
    }
}
// Math side of the section: acquire it and lend it to the unpacker until the tilizes are done.
ALWI void math_open() {
    MATH((llk_math_wait_for_dest_available()));
    MATH((_llk_tile_regs_borrow_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>()));
    MATH((_llk_tile_regs_return_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>()));
}
// Math side: n tiles transposed in place.
ALWI void math_section(uint32_t n_transposed) {
    math_open();
    for (uint32_t d = 0; d < n_transposed; ++d) {
        MATH((llk_math_transpose_dest(d)));
    }
    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
}

#ifdef TRISC_MATH
// DEST tile zd filled with +0.0 (the bit pattern 0) in bfloat16: fill_tile's face walk with the store format named
// (SFPSTORE FP16B, the DEST format of this 16-bit-DEST kernel) where fill_tile stores DEFAULT (raw LLK: header).
inline void zero_fill_face_bf16() {
#pragma GCC unroll 8
    for (uint32_t d = 0; d < 8; d++) {
        TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::FP16B, ADDR_MOD_7, 0, 0);
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();
    }
}
inline void zero_fill_tile(uint32_t zd) {
    TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);
    TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, 0);
    _llk_math_eltwise_unary_sfpu_params_(zero_fill_face_bf16, zd, VectorMode::RC);
}

// OwnerPacks: DEST tiles t (slice k of j-tile 2q, "lo") and t + 1 (slice k of 2q + 1, "hi"), each [f0 f1 | f2 f3] =
// [i_local 2k | 2k + 1], become, transposed within the faces, t = [lo f0 f1 | hi f0 f1] (i_local 2k: j 0-63 of the
// pair, 64 consecutive result rows) and t + 1 = [lo f2 f3 | hi f2 f3] (2k + 1). Two passes of four faces through SrcB
// (as the face-swapping transpose: 64 SrcB rows, one dummy SrcB valid each): first lo f2, f3 and hi f0, f1 crossed,
// then lo f0, f1 and hi f2, f3 in place. The face moves are llk_math_transpose_dest's, at other DEST rows. One replay
// of four face reads and four writes a pass (cheaper than the within-face transpose a tile).
inline void pair_transpose_init() {
    _llk_math_transpose_dest_addrmod_();
    load_replay_buf<0, 32>([] {
        _llk_math_transpose_dest_emit_face_read_<false>(0, 32);
        _llk_math_transpose_dest_emit_face_read_<false>(16, 48);
        _llk_math_transpose_dest_emit_face_read_<false>(32, 64);
        _llk_math_transpose_dest_emit_face_read_<false>(48, 80);
        _llk_math_transpose_dest_emit_face_write_<false>(0, 64);
        _llk_math_transpose_dest_emit_face_write_<false>(16, 80);
        _llk_math_transpose_dest_emit_face_write_<false>(32, 32);
        _llk_math_transpose_dest_emit_face_write_<false>(48, 48);
        _llk_math_transpose_dest_emit_face_read_<false>(0, 0);
        _llk_math_transpose_dest_emit_face_read_<false>(16, 16);
        _llk_math_transpose_dest_emit_face_read_<false>(32, 96);
        _llk_math_transpose_dest_emit_face_read_<false>(48, 112);
        _llk_math_transpose_dest_emit_face_write_<false>(0, 0);
        _llk_math_transpose_dest_emit_face_write_<false>(16, 16);
        _llk_math_transpose_dest_emit_face_write_<false>(32, 96);
        _llk_math_transpose_dest_emit_face_write_<false>(48, 112);
    });
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
inline void pair_transpose(uint32_t t) {
    _set_dst_write_addr_<DstTileShape::Tile32x32>(t);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    TTI_REPLAY(0, 16, 0, 0, 0, 0);
    TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    TTI_REPLAY(16, 16, 0, 0, 0, 0);
    TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
#endif

// OwnerPacks: n pairs (DEST 2d, 2d + 1) pair-transposed.
ALWI void math_pair_section(uint32_t n_pairs) {
    math_open();
    for (uint32_t d = 0; d < n_pairs; ++d) {
        MATH((pair_transpose(2 * d)));
    }
    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
}

// A section of its own whose DEST tile 0 is +0.0, open on the pack side (tile_regs_wait done; the caller packs and
// releases): math fills the tile, the unpacker takes no part.
#ifdef TRISC_MATH
// Pad rows in place: tile rows [0, lo) and [hi0, hi1) of DEST tile d made +0.0 before its transpose. A tile
// row r is DEST rows r and r + 16 of the tile (faces 0, 1) for r < 16, r + 16 and r + 32 (faces 2, 3) otherwise;
// ZEROACC clears one DEST row at the base _set_dst_write_addr_ sets plus `row` (ADDR_MOD_1: no counter increment).
// Raw LLK: no kernel-library helper zeroes chosen rows of a DEST tile. It is what lets a padded stripe be read in
// place; the zeroing itself costs little beside the copy it saves.
inline void zero_pad_row(uint32_t r) {
    const uint32_t row = r < 16 ? r : r + 16;
    TT_ZEROACC(p_zeroacc::CLR_SPECIFIC, 0 /*use_32_bit_mode*/, 0 /*clear_zero_flags*/, ADDR_MOD_1, row);
    TT_ZEROACC(p_zeroacc::CLR_SPECIFIC, 0 /*use_32_bit_mode*/, 0 /*clear_zero_flags*/, ADDR_MOD_1, row + 16);
}
inline void zero_pad_rows_transpose(uint32_t n, uint32_t lo, uint32_t hi0, uint32_t hi1) {
    for (uint32_t d = 0; d < n; ++d) {
        _set_dst_write_addr_<DstTileShape::Tile32x32>(d);
        for (uint32_t r = 0; r < lo; ++r) {
            zero_pad_row(r);
        }
        for (uint32_t r = hi0; r < hi1; ++r) {
            zero_pad_row(r);
        }
        _llk_math_transpose_dest_(d);
    }
}
#endif

// math_section with the pad rows of each tile zeroed before its transpose (pad rows in place).
ALWI void math_section_pad(uint32_t n_transposed, uint32_t lo, uint32_t hi0, uint32_t hi1) {
    math_open();
    MATH((zero_pad_rows_transpose(n_transposed, lo, hi0, hi1)));
    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
}

ALWI void zero_section() {
    MATH((llk_math_wait_for_dest_available()));
    MATH((zero_fill_tile(0)));
    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
    tile_regs_wait();
}
}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);  // this cluster's units
    // LocalStripes: this cluster's first unit and its input shard's pages [shard_first, shard_first + shard_pages)
    [[maybe_unused]] const uint32_t unit_start = get_arg(args::unit_start);
    [[maybe_unused]] const uint32_t shard_first = get_arg(args::shard_first);
    [[maybe_unused]] const uint32_t shard_pages = get_arg(args::shard_pages);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t st = get_arg(args::stripe_tiles);  // jbt * sw: tiles of a j-block's padded width
    constexpr uint32_t sw = get_arg(args::stride_w);
    constexpr uint32_t jbt = get_arg(args::j_block_tiles);
    constexpr uint32_t c_real = get_arg(args::in_channels);
    constexpr uint32_t cp = get_arg(args::cp);
    constexpr uint32_t c_front = get_arg(args::c_front);
    constexpr uint32_t K = get_arg(args::b_tiles);
    constexpr uint32_t I_u = get_arg(args::row_groups_per_unit);
    constexpr uint32_t out_mode = get_arg(args::out_mode);
    constexpr uint32_t m = get_arg(args::out_row_tiles);
    constexpr uint32_t block = get_arg(args::dest_block_tiles);
    constexpr uint32_t b_depth = get_arg(args::b_depth);
    // b_all_first: cb_b_rows entries a NEO, and stage B of every j-tile run before the first stage C group
    constexpr uint32_t b_slots = get_arg(args::b_slots);
    constexpr bool b_all_first = get_arg(args::b_all_first) != 0;
    static_assert(b_slots >= b_depth && (!b_all_first || b_slots >= jbt), "cb_b_rows holds the B entries in flight");
    constexpr bool contiguous = get_arg(args::contiguous) != 0;  // ContiguousStripe
    constexpr uint32_t wt_in = get_arg(args::in_w_tiles);         // ContiguousStripe: stripe tiles, W / 32
    constexpr uint32_t in_w = get_arg(args::in_w);
    constexpr uint32_t left = get_arg(args::pad_left);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    [[maybe_unused]] constexpr uint32_t tile_units = get_arg(args::tile_bytes) / 16;  // a tile in 16-B units
    constexpr uint32_t stripe_w = contiguous ? wt_in : st;        // tiles of one stripe row
    constexpr uint32_t x_per_unit = contiguous ? c_real : c_real * jbt;  // X_c entries held for the j-tile loop
    [[maybe_unused]] constexpr uint32_t x_rows_n = st * tile_rows;       // ContiguousStripe: x-rows of an X_c entry
    constexpr bool in_place = get_arg(args::in_place) != 0;  // LocalStripes: stripes in this core's shard read there
    [[maybe_unused]] constexpr uint32_t in_h = get_arg(args::in_h);
    [[maybe_unused]] constexpr uint32_t top = get_arg(args::pad_top);
    [[maybe_unused]] constexpr uint32_t out_h = get_arg(args::out_h);
    [[maybe_unused]] constexpr uint32_t sh = get_arg(args::stride_h);
    [[maybe_unused]] constexpr uint32_t num_ib = get_arg(args::num_i_blocks);
    [[maybe_unused]] constexpr uint32_t shard_alloc = get_arg(args::shard_alloc_rows);  // rows a shard's allocation
    // Pad rows in place: a stripe whose data rows lie in this core's shard is consumed in place, its window
    // starting at its first pad row, up to pad_margin rows below the shard's base (0: the stripe holds no pad row)
    [[maybe_unused]] constexpr bool pad_in_place = get_arg(args::pad_in_place) != 0;
    [[maybe_unused]] constexpr uint32_t pad_margin = get_arg(args::pad_margin_rows);
    static_assert(pad_margin < 32, "pad_rows_in_place: a window starts less than a tile height before its data");
    // cb_in_shard (the input's own shard, borrowed) is bound only for LocalStripes
    constexpr auto in_shard_token = dfb::get_token_if_present<"in_shard">();
    [[maybe_unused]] constexpr uint32_t in_shard = operand_or_zero(in_shard_token);
    static_assert(!in_place || is_bound(in_shard_token), "LocalStripes binds cb_in_shard");
    static_assert(!in_place || contiguous, "LocalStripes is ContiguousStripe's split");
    static_assert(!in_place || c_real <= 32, "LocalStripes: a channel mask is 32 bits");
    static_assert(st == jbt * sw, "a j-block is jbt j-tiles of sw tiles");
    static_assert(K == sw * cp, "a B block is sw * Cp tiles wide");
    static_assert(out_mode != OUT_ROWS || I_u * m <= K, "the row-groups of a unit fit the B block");
    static_assert(!contiguous || wt_in * tile_rows == in_w, "ContiguousStripe: a stripe row is whole tiles");
    static_assert(!contiguous || left + in_w <= x_rows_n, "ContiguousStripe: the padded row fits the X_c entry");
    // LocalStripes+OwnerPacks: the result row-groups in this core's own output shard [own_first, own_end) packed there
    constexpr bool owner = get_arg(args::owner) != 0;
    [[maybe_unused]] constexpr uint32_t out_w = get_arg(args::out_w);
    [[maybe_unused]] const uint32_t own_first = get_arg(args::out_first);
    [[maybe_unused]] const uint32_t own_end = own_first + get_arg(args::out_rows);
    [[maybe_unused]] const uint32_t out_base_16B = get_arg(args::out_base_16B);
    static_assert(!owner || (out_mode == OUT_FACES && in_place), "OwnerPacks: LocalStripes in faces mode");
    static_assert(!owner || (jbt % 2 == 0 && b_depth == 2 && block >= 2 && I_u <= 16 && I_u <= 2 * K),
                  "OwnerPacks: j-tile pairs in groups of two, a pair a half section, one descriptor a row-group");
    // W = C: writer hart w drains NEO w alone, so both sides may skip an entry pair with no row-group through cb_out
    [[maybe_unused]] constexpr bool skip_empty = get_arg(args::writer_threads) == C;
    // Stage B's blocks: PB tiles a pack (with no padded channel the B row is DEST's stride-column-major order itself,
    // so a block may span stride columns), b_sec tiles a section (whole blocks)
    constexpr bool b_dense = cp == c_real;
    constexpr uint32_t PB = b_dense ? largest_divisor_le(K, block) : largest_divisor_le(c_real, block);
    constexpr uint32_t b_sec = (block / PB) * PB;

    DataflowBuffer stripe_rows(dfb::stripe_rows);
    DataflowBuffer x_rows(dfb::x_rows);
    DataflowBuffer b_rows(dfb::b_rows);
    DataflowBuffer out(dfb::out);

    compute_kernel_hw_startup(dfb::stripe_rows, dfb::x_rows);
    transpose_dest_init<false /*32-bit*/, true /*faces*/>(dfb::stripe_rows);
    fill_tile_init();  // ADDR_MOD_7 and the SFPU config of zero_fill_tile; the DEST transposes use ADDR_MOD_0..2 only
#ifdef TRISC_UNPACK
    // The unpacker's target: the engine's one descriptor, re-programmed at each stage switch (select_target); the
    // tilize's strides and its transpose bits set once by the init (the simulator requires an init before the first
    // UNPACR; its MOP is never run: every tile is one UNPACR_TILIZE word).
    UnpackTarget unp;
    const uint32_t nfc = get_operand_tensor_shape(get_operand_id(dfb::stripe_rows)).num_faces_c_dim;
    const UnpackView view_s = ring_view(dfb::stripe_rows);
    const UnpackView view_x = ring_view(dfb::x_rows);
    const UnpackView view_b = ring_view(dfb::b_rows);
    [[maybe_unused]] UnpackView view_sh{};
    if constexpr (in_place) {
        view_sh = shard_view(in_shard, get_my_thread_id(), pad_margin * (get_arg(args::in_row_bytes) / 16));
    }
    select_target(unp, view_s, stripe_w, nfc);
    _llk_unpack_tilize_to_dest_init_(
        ckernel::trisc::BFD_ID_UNP0, stripe_w, 1, get_operand_tensor_shape(get_operand_id(dfb::stripe_rows)));
    unp.stride_cur = stripe_w * nfc;
#endif
#ifdef TRISC_PACK
    [[maybe_unused]] PackTarget ptarget;  // OwnerPacks: what the packer's descriptor points at
#endif

    // ------------------------------------------------------------------------------------------- the zeros, first
    // Every slot's zeros, before the first stripe: ContiguousStripe's pad x-rows [0, left) and [left + W, x_rows_n) of
    // each X_c slot (32 x-rows a pack at block_c_index), and the padded-channel columns of each B slot (one tile
    // column a pack). Each slot is reserved here and again when its data is packed; the data overwrites any overlap.
    if constexpr (contiguous && (left > 0 || left + in_w < x_rows_n)) {
        x_rows.reserve_back(x_per_unit);  // every X_c slot of this NEO
        pack_untilize_dest_init<1, 1>(dfb::x_rows);
        zero_section();
        for (uint32_t k = 0; k < x_per_unit; ++k) {
            [[maybe_unused]] uint32_t off = 0;
            PACK((off = entry_ahead(dfb::x_rows, k)));
            for (uint32_t r = 0; r < left; r += tile_rows) {
                pack_untilize_dest<1, 1>(dfb::x_rows, 1, off + r, 0);
            }
            for (uint32_t r = left + in_w; r < x_rows_n; r += tile_rows) {
                pack_untilize_dest<1, 1>(dfb::x_rows, 1, off + min_u32(r, x_rows_n - tile_rows), 0);
            }
        }
        tile_regs_release();
        pack_untilize_uninit(dfb::x_rows);
    }
    if constexpr (cp > c_real) {
        b_rows.reserve_back(b_slots);  // every B slot of this NEO
        pack_untilize_dest_init<1, K>(dfb::b_rows);
        zero_section();
        for (uint32_t k = 0; k < b_slots; ++k) {
            [[maybe_unused]] uint32_t off = 0;
            PACK((off = entry_ahead(dfb::b_rows, k)));
            for (uint32_t a = 0; a < sw; ++a) {
                for (uint32_t ch = 0; ch < cp; ++ch) {
                    if (ch < c_front || ch >= c_front + c_real) {
                        pack_untilize_dest<1, K>(dfb::b_rows, 1, off + a * cp + ch, 0);
                    }
                }
            }
        }
        tile_regs_release();
        pack_untilize_uninit(dfb::b_rows);
    }

    // stage A of one channel: the stripe at L1 row `srow` of `operand` (the unpacker's tilize operand, already
    // initialized) -> its X_c entry (ContiguousStripe: one at x-row offset `left`; TripleTranspose: one a j-tile).
    // Pad rows in place: tile rows [0, zlo) and [zhi0, zhi1) are pad rows of an in-place stripe, made +0.0
    auto channel_to_xrows = [&](uint32_t operand, uint32_t srow, uint32_t zlo = 0, uint32_t zhi0 = 0,
                                uint32_t zhi1 = 0) {
        if constexpr (contiguous) {
            const bool padded = zlo > 0 || zhi0 < zhi1;
            x_rows.reserve_back(1);
            for (uint32_t t0 = 0; t0 < wt_in; t0 += block) {
                const uint32_t n = min_u32(block, wt_in - t0);
                unpack_open();
                UNPACK((tilize_to_dest(unp, operand, srow, t0, n, 0)));
                unpack_close(n);
                if (padded) {
                    math_section_pad(n, zlo, zhi0, zhi1);
                } else {
                    math_section(n);
                }
                tile_regs_wait();
                // DEST tile d -> x-rows left + (t0 + d) * 32 ... + 31 (block_c_index = an L1 row offset).
                pack_untilize_dest<1, 1>(dfb::x_rows, n, left + t0 * tile_rows, 0);
                tile_regs_release();
            }
            x_rows.push_back(1);
        } else {
            // tilize the sw tiles of j-tile jt into DEST, transpose them there, pack-untilize them stacked as one
            // X_c entry
            for (uint32_t jt = 0; jt < jbt; ++jt) {
                x_rows.reserve_back(1);
                unpack_open();
                UNPACK((tilize_to_dest(unp, operand, srow, jt * sw, sw, 0)));
                unpack_close(sw);
                math_section(sw);
                tile_regs_wait();
                pack_untilize_dest<1, 1>(dfb::x_rows, sw);
                tile_regs_release();
                x_rows.push_back(1);
            }
        }
    };
    [[maybe_unused]] const uint32_t thread = get_my_thread_id();

    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster
    [[maybe_unused]] uint32_t desc_row0 = 0, tile_off = 0;  // OwnerPacks: the unit the descriptors were programmed for
    for (uint32_t round = 0; round < rounds; ++round) {
        // --------------------------------------------------------------------------------------------- stage A
        // The channel loop holds only stage A: its pack init is set once a unit, its unpacker retargeted (LocalStripes:
        // twice in a unit with an in-place stripe, at the shard's descriptor, then at the ring's).
        // LocalStripes: X_c slot of each channel (stage A's order: the in-place channels first, then the ring's
        // entries); the other regimes: slot c is channel c.
        [[maybe_unused]] uint32_t slot_of[c_real];
        // OwnerPacks: this NEO's unit of the round (the writer's dealing), its first result row and valid row-groups. A
        // NEO with no unit of its own this round repeats the round's first unit: it packs nothing in place (its partial
        // pairs' tails could land after that unit's NEO wrote those rows), so its own shard is empty.
        [[maybe_unused]] uint32_t row0 = 0, i_valid = 0, o_first = own_first, o_end = own_end;
        if constexpr (owner) {
            const uint32_t local = round * C + thread;
            const uint32_t u = unit_start + (local < num_units ? local : round * C);
            const uint32_t ib = u % num_ib;
            row0 = ((u / num_ib) * out_h + ib * I_u) * out_w;
            i_valid = min_u32(I_u, out_h - ib * I_u);
            if (local >= num_units) {
                o_first = o_end = 0;
            }
            // The descriptors stay when this unit's first row lies a whole number of 2-KiB tiles past the unit they
            // were programmed for (the tile index takes the difference); otherwise they are moved to this unit's rows.
            if (round == 0 || row0 < desc_row0 || (row0 - desc_row0) % (2 * tile_rows) != 0) {
                PACK((pair_desc_init(ptarget, out_base_16B, row0 - own_first, out_w, I_u)));
                desc_row0 = row0;
            }
            tile_off = (row0 - desc_row0) / (2 * tile_rows);
        }
        pack_untilize_dest_init<1, 1>(dfb::x_rows);
        if constexpr (in_place) {
            // This NEO's unit of the round (as the reader deals: local = round * C + thread), and which of its stripes
            // lie in this core's shard: all Y_valid rows data rows, inside pages [shard_first, shard_first +
            // shard_pages), the 32-row tile window inside the allocation (the reader decides the same).
            const uint32_t local = round * C + thread;
            const uint32_t u = unit_start + (local < num_units ? local : round * C);
            const uint32_t ib = u % num_ib;
            const uint32_t n_img = u / num_ib;
            const uint32_t y0 = ib * I_u * sh;
            const uint32_t y_valid = min_u32(I_u, out_h - ib * I_u) * sh;
            uint32_t local_mask = 0;
            uint32_t srow_of[c_real];  // the stripe's L1 row (one tile wide) from the shard descriptor's base
            // The stripe's data rows [rs, re) (the host's CallPlan._rows). Without pad_in_place a stripe holding a pad
            // row is copied (rs = 0, re = y_valid); with it, in place when its data rows lie in this core's shard and
            // its 32-row window, from rs rows before the first data row, starts at most pad_margin rows below the
            // shard and ends inside the allocation (the host's local_mask decides the same).
            const uint32_t rs = pad_in_place && y0 < top ? min_u32(top - y0, y_valid) : 0;
            const uint32_t re_data = top + in_h > y0 ? min_u32(top + in_h - y0, y_valid) : 0;
            const uint32_t re = !pad_in_place ? y_valid : (re_data > rs ? re_data : rs);
            if ((pad_in_place || (y0 >= top && y0 + y_valid <= top + in_h)) && re > rs) {
                for (uint32_t c = 0; c < c_real; ++c) {
                    const uint32_t first = (n_img * c_real + c) * in_h + (y0 + rs - top);
                    // the window's first row from the shard's first page (negative: below the shard)
                    const int32_t w = static_cast<int32_t>(first - rs) - static_cast<int32_t>(shard_first);
                    if (first >= shard_first && first + (re - rs) <= shard_first + shard_pages &&
                        w + static_cast<int32_t>(pad_margin) >= 0 &&
                        w + static_cast<int32_t>(tile_rows) <= static_cast<int32_t>(shard_alloc)) {
                        local_mask |= 1u << c;
                        // page pitch = stripe pitch (W % 32 = 0)
                        srow_of[c] = static_cast<uint32_t>(w + static_cast<int32_t>(pad_margin)) * wt_in;
                    }
                }
            }
            uint32_t slot = 0;
            if (local_mask) {  // the in-place channels first: nothing to wait for
                UNPACK((select_target(unp, view_sh, stripe_w, nfc)));
                for (uint32_t c = 0; c < c_real; ++c) {
                    if (local_mask & (1u << c)) {
                        channel_to_xrows(in_shard, srow_of[c], rs, re, y_valid);
                        slot_of[c] = slot++;
                    }
                }
            }
            // then the ring's entries in the reader's order: the tokens (in-place channels: the wait, a dummy unpack
            // that orders the pop after it, TEN-4746, and the pop), then the copies; channels ascending in each
            UNPACK((select_target(unp, view_s, stripe_w, nfc)));
            for (uint32_t c = 0; c < c_real; ++c) {
                if (local_mask & (1u << c)) {
                    stripe_rows.wait_front(1);
                    UNPACK((llk_unpack_dummy(dfb::stripe_rows)));
                    stripe_rows.pop_front(1);
                }
            }
            for (uint32_t c = 0; c < c_real; ++c) {
                if (!(local_mask & (1u << c))) {
                    stripe_rows.wait_front(1);
                    [[maybe_unused]] uint32_t srow = 0;
                    UNPACK((srow = entry_row(dfb::stripe_rows, 0)));
                    channel_to_xrows(dfb::stripe_rows, srow);
                    slot_of[c] = slot++;
                    stripe_rows.pop_front(1);
                }
            }
        } else {
            UNPACK((select_target(unp, view_s, stripe_w, nfc)));
            for (uint32_t c = 0; c < c_real; ++c) {
                stripe_rows.wait_front(1);
                [[maybe_unused]] uint32_t srow = 0;
                UNPACK((srow = entry_row(dfb::stripe_rows, 0)));
                channel_to_xrows(dfb::stripe_rows, srow);
                stripe_rows.pop_front(1);
            }
        }
        pack_untilize_uninit(dfb::x_rows);

        x_rows.wait_front(x_per_unit);  // TripleTranspose: entry c * jbt + jt; ContiguousStripe: entry c
        // OwnerPacks: the j-tiles in descending order (x = 0 is the last j-tile), so a partial last pair's garbage rows
        // are overwritten by the next row-group's first pair, packed later (fold_owner_rule.h)
        auto jt_of = [&](uint32_t x) -> uint32_t { return owner ? jbt - 1 - x : x; };
        for (uint32_t g0 = 0; g0 < jbt; g0 += b_depth) {
            const uint32_t g1 = g0 + min_u32(b_depth, jbt - g0);
            // ----------------------------------------------------------------------------------------- stage B
            // tile (ch, a) = column a of channel ch's X_c rows of j-tile jt (rows of sw * 32) tilized into DEST,
            // transposed, pack-untilized at a * Cp + c_front + ch: a stride column's C_real tiles one block
            // b_all_first (OwnerPacks): every j-tile's stage B in the first group, stage C in groups of D
            const uint32_t bx0 = b_all_first ? (g0 == 0 ? 0 : jbt) : g0;
            const uint32_t bx1 = b_all_first ? jbt : g1;
            if (bx0 < bx1) {
                UNPACK((select_target(unp, view_x, sw, nfc)));
            }
            for (uint32_t x = bx0; x < bx1; ++x) {
                const uint32_t jt = jt_of(x);
                b_rows.reserve_back(1);
                if (x == bx0) {
                    PACK((b_block_pack_init<PB, K>(dfb::b_rows)));
                }
                // tile (a, ch) is index t = a * C_real + ch, at DEST t - t0 of its section; unpacked channel by channel
                // (one row write a channel a section), packed PB tiles a block at a * Cp + c_front + ch
                [[maybe_unused]] uint32_t bbase = 0;
                [[maybe_unused]] ckernel::TensorShape bshape{};
                PACK((bbase = entry_cursor_base(dfb::b_rows)));
                PACK((bshape = get_output_tensor_shape(get_output_id(dfb::b_rows))));
                for (uint32_t t0 = 0; t0 < c_real * sw; t0 += b_sec) {
                    const uint32_t n = min_u32(b_sec, c_real * sw - t0);
                    unpack_open();
                    for (uint32_t ch = 0; ch < c_real; ++ch) {
                        bool row_set = false;
                        for (uint32_t a = 0; a < sw; ++a) {
                            const uint32_t t = a * c_real + ch;
                            if (t < t0 || t >= t0 + n) {
                                continue;
                            }
                            if (!row_set) {
                                if constexpr (contiguous) {
                                    UNPACK((set_row(unp, dfb::x_rows,
                                                    entry_row(dfb::x_rows, in_place ? slot_of[ch] : ch) +
                                                        jt * sw * tile_rows)));
                                } else {
                                    UNPACK((set_row(unp, dfb::x_rows, entry_row(dfb::x_rows, ch * jbt + jt))));
                                }
                                row_set = true;
                            }
                            UNPACK((tile(unp, a, t - t0)));
                        }
                    }
                    unpack_close(n);
                    math_section(n);
                    tile_regs_wait();
                    for (uint32_t t = t0; t < t0 + n; t += PB) {
                        PACK((b_block_pack(bshape, t - t0, bbase + (t / c_real) * cp + c_front + t % c_real)));
                    }
                    tile_regs_release();
                }
                if (x + 1 == bx1) {
                    pack_untilize_uninit(dfb::b_rows);
                }
                b_rows.push_back(1);
            }

            // ----------------------------------------------------------------------------------------- stage C
            // slice k of a held B entry = its rows of 32 elements k * 32 ... k * 32 + 31 (one tile wide)
            UNPACK((select_target(unp, view_b, 1, nfc)));
            if constexpr (out_mode == OUT_FACES) {
                // Within-face transpose (no face swap): tile k = [i_local 2k: 32 rows][2k + 1: 32 rows].
                transpose_dest_init<false, false>(dfb::b_rows);
                if constexpr (owner) {
                    PACK((owner_pack_init(ptarget, dfb::out)));
                    MATH((pair_transpose_init()));
                } else {
                    PACK((out_pack_init(dfb::out)));
                }
            } else if constexpr (out_mode == OUT_ROWS) {
                pack_untilize_dest_init<1, m>(dfb::out);
            } else {
                pack_untilize_dest_init<1, K>(dfb::out);
            }
            if constexpr (owner) {
                // OwnerPacks: the group's j-tiles two at a time (descending: hi = 2q + 1, then lo = 2q), slice k of each
                // in one section (lo at DEST 2d, hi at 2d + 1), pair-transposed so DEST 2d + h holds row-group 2k + h of
                // the pair: 64 consecutive result rows, one whole-tile pack into the own shard; a row-group not in
                // place goes to cb_out as a whole tile (hi's entry: row-groups 0 .. K - 1, lo's: K .. 2K - 1).
                for (uint32_t x = g0; x < g1; x += 2) {
                    const uint32_t jhi = jt_of(x);
                    [[maybe_unused]] const uint32_t q = jhi / 2;
                    b_rows.wait_front(2);
                    [[maybe_unused]] uint32_t base = 0, col_lo = 0, col_hi = 0;
                    [[maybe_unused]] bool by_index = false;
#ifdef TRISC_UNPACK
                    {
                        const uint32_t brow_hi = entry_row(dfb::b_rows, 0), brow_lo = entry_row(dfb::b_rows, 1);
                        base = min_u32(brow_hi, brow_lo);
                        col_hi = brow_hi - base;
                        col_lo = brow_lo - base;
                        by_index = (col_hi > col_lo ? col_hi : col_lo) + (K - 1) * 32 < 2048;
                        if (!by_index) {
                            col_hi = brow_hi;
                            col_lo = brow_lo;
                        }
                    }
#endif
                    const owner::Range r = owner::pair_range(row0, i_valid, jhi, out_w, tile_rows, o_first, o_end);
                    const bool hazard = r.lo > 0 || r.hi < i_valid;  // i_valid > 0 always
                    const bool via_out = hazard || !skip_empty;
                    if (via_out) {
                        out.reserve_back(2);
                    }
                    [[maybe_unused]] uint32_t etile[2] = {0, 0};
                    PACK((etile[0] = out_entry_tile_ahead(dfb::out, 0, tile_units)));
                    PACK((etile[1] = out_entry_tile_ahead(dfb::out, 1, tile_units)));
                    constexpr uint32_t half = block / 2;
                    // The sections with a row-group through cb_out first, the entries pushed after the last of them,
                    // so the writer's writes overlap the in-place sections (jbt >= 4: a partial pair's garbage lands
                    // on the next row-group's pair 0, in a later group; jbt = 2: ascending, the next row-group packs
                    // later).
                    constexpr uint32_t nsec = (K + half - 1) / half;
                    uint32_t order[nsec];
                    uint32_t push_at = 0;
                    {
                        uint32_t front = 0, back = nsec;
                        for (uint32_t sct = 0; sct < nsec; ++sct) {
                            const uint32_t a0 = 2 * sct * half;
                            const uint32_t a1 = min_u32(2 * (sct + 1) * half, i_valid);
                            const bool h = a0 < a1 && (a0 < r.lo || a1 > r.hi);
                            if (h || jbt < 4) {
                                order[front++] = sct;
                                if (h) {
                                    push_at = front - 1;
                                }
                            } else {
                                order[--back] = sct;
                            }
                        }
                        for (uint32_t a = front, b = nsec - 1; a < b; ++a, --b) {  // the in-place ones ascending
                            const uint32_t tmp = order[a];
                            order[a] = order[b];
                            order[b] = tmp;
                        }
                    }
                    for (uint32_t idx = 0; idx < nsec; ++idx) {
                        const uint32_t k0 = order[idx] * half;
                        const uint32_t n = min_u32(half, K - k0);
                        unpack_open();
#ifdef TRISC_UNPACK
                        if (by_index) {
                            set_row(unp, dfb::b_rows, base);
                            for (uint32_t d = 0; d < n; ++d) {
                                tile(unp, col_lo + (k0 + d) * 32, 2 * d);
                                tile(unp, col_hi + (k0 + d) * 32, 2 * d + 1);
                            }
                        } else {
                            for (uint32_t d = 0; d < n; ++d) {
                                tilize_to_dest(unp, dfb::b_rows, col_lo + (k0 + d) * 32, 0, 1, 2 * d);
                                tilize_to_dest(unp, dfb::b_rows, col_hi + (k0 + d) * 32, 0, 1, 2 * d + 1);
                            }
                        }
#endif
                        unpack_close(2 * n);
                        math_pair_section(n);
                        tile_regs_wait();
#ifdef TRISC_PACK
                        if (via_out && !hazard && idx == 0) {  // fillers (W < C): each pushed entry gets a pack
                            pack_pair_out(ptarget, 0, etile[0]);
                            pack_pair_out(ptarget, 0, etile[1]);
                        }
                        for (uint32_t d = 0; d < n; ++d) {
                            for (uint32_t h = 0; h < 2; ++h) {
                                const uint32_t il = 2 * (k0 + d) + h;
                                if (il >= i_valid) {
                                    continue;
                                }
                                const uint32_t t = 2 * d + h;
                                if (il >= r.lo && il < r.hi) {
                                    pack_pair_shard(ptarget, t, il, q + tile_off);
                                } else {
                                    pack_pair_out(ptarget, t, etile[il / K] + il % K);
                                }
                            }
                        }
#endif
                        tile_regs_release();
                        if (via_out && idx == push_at) {
                            out.push_back(2);
                        }
                    }
                    b_rows.pop_front(2);
                }
            } else
            for (uint32_t jt = g0; jt < g1; ++jt) {
                b_rows.wait_front(1);
                [[maybe_unused]] uint32_t brow = 0;
                UNPACK((brow = entry_row(dfb::b_rows, 0)));
                // One section: n slices k0 + d tilized into DEST d, transposed. The slice is addressed through the
                // unpacker's tile counter (k * 32 tile columns of a one-tile-wide row, one L1 offset write a
                // section) where the counter reaches (11 bits), else by one offset write a slice.
                auto load = [&](uint32_t k0, uint32_t n) {
                    unpack_open();
                    constexpr bool by_index = (K - 1) * 32 < 2048;
                    if constexpr (by_index) {
                        UNPACK((set_row(unp, dfb::b_rows, brow)));
                    }
                    for (uint32_t d = 0; d < n; ++d) {
                        if constexpr (by_index) {
                            UNPACK((tile(unp, (k0 + d) * 32, d)));
                        } else {
                            UNPACK((tilize_to_dest(unp, dfb::b_rows, brow + (k0 + d) * 32, 0, 1, d)));
                        }
                    }
                    unpack_close(n);
                    math_section(n);
                };
                if constexpr (out_mode == OUT_FACES) {
                    out.reserve_back(1);
                    [[maybe_unused]] uint32_t tile0 = 0;
                    PACK((tile0 = out_entry_tile0(dfb::out, tile_units)));
                    for (uint32_t k0 = 0; k0 < K; k0 += block) {
                        const uint32_t n = min_u32(block, K - k0);
                        load(k0, n);
                        tile_regs_wait();
                        for (uint32_t d = 0; d < n; ++d) {
                            PACK((out_pack(d, tile0 + k0 + d)));
                        }
                        tile_regs_release();
                    }
                    out.push_back(1);
                } else if constexpr (out_mode == OUT_ROWS) {
                    // One entry per output row-group i_local < I_u: tiles i_local * m ... + m - 1 side by side.
                    // Tiles past I_u * m hold only rows f >= I_u * C' (no result row): not packed.
                    for (uint32_t e = 0; e < I_u; ++e) {
                        out.reserve_back(1);
                        for (uint32_t k0 = 0; k0 < m; k0 += block) {
                            const uint32_t n = min_u32(block, m - k0);
                            load(e * m + k0, n);
                            tile_regs_wait();
                            for (uint32_t d = 0; d < n; ++d) {
                                pack_untilize_dest<1, m>(dfb::out, 1, k0 + d, d);
                            }
                            tile_regs_release();
                        }
                        out.push_back(1);
                    }
                } else {
                    out.reserve_back(1);
                    for (uint32_t k0 = 0; k0 < K; k0 += block) {
                        const uint32_t n = min_u32(block, K - k0);
                        load(k0, n);
                        tile_regs_wait();
                        for (uint32_t d = 0; d < n; ++d) {
                            pack_untilize_dest<1, K>(dfb::out, 1, k0 + d, d);
                        }
                        tile_regs_release();
                    }
                    out.push_back(1);
                }
                b_rows.pop_front(1);
            }
            if constexpr (out_mode == OUT_FACES) {
                transpose_dest_init<false, true>(dfb::b_rows);  // stages A and B transpose faces too
            } else {
                pack_untilize_uninit(dfb::out);
            }
        }
        x_rows.pop_front(x_per_unit);
    }
}
