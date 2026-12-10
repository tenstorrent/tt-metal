// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul reader: block operation `load_operand_blocks` of the per-NEO and the shared regimes, with or without a K
// split (the multicast regime's strip readers are matmul_reader_mcast.cpp).
//
// K split (SPLIT_K): the cluster reads the K slice [k_begin, k_begin + num_k_blocks * k_block_tiles) of each of its
// units; the cluster that owns the round adds the other slices' partial sums (matmul_compute.cpp, matmul_writer.cpp).
//
// Per-NEO regime (shared = 0): reader hart p of R feeds NEOs p, p+R, ... (C/R of them) through the STRIDED rings, in
// strict rotation. NEO t's unit in round r is unit `first_unit + r*C + t` of this cluster when it exists, else the
// round's first unit (padding: every NEO takes the same number of entries; the writer stores the recomputed unit
// again).
//
// Shared regime (shared = 1): a round's C units cover round_m x round_n units, and in0 / in1 are STRIDED -> ALL rings:
// every NEO sees every entry. Per K-chunk the round's union strips are read once: a's (round_m * sub_block_m) x
// k_block_tiles and b's k_block_tiles x (round_n * sub_block_n), row-major, and each NEO indexes its own rows and
// columns. A NEO takes the ring's entries one op (one whole chunk) per reader's region in rotation (its tile counter
// j % R serves its op j), so hart p reads whole chunks j = p, p + R, ... of the cluster's chunk sequence
// (round-major). Every round is whole: no padding.
//
// Per unit and K-chunk, NEO t receives
//   in0: the block sub_block_m x k_block_tiles, local index i*k_block_tiles + k (row-major)
//   in1: the block k_block_tiles x sub_block_n, local index k*sub_block_n + j (row-major)
// which is exactly what the compute kernel waits for and pops per chunk. A reduction step k is one K tile of a
// matrix product, or, for a matrix-vector product (`mv_rows` > 0, matmul_program_artifacts.geometry), the pair
// (h, kt) = (k / a_kt, k % a_kt): in0 is then the vector's K tile kt placed in row h of a zero tile (built here),
// in1 is a's tile of row h of the unit's row block (transposed by the matmul unpacker).
//
// Two ring protocols, chosen per ring on the host (in0_explicit / in1_explicit):
//   implicit sync  one tagged read per entry, one entry each NEO in rotation; the DM0 handler posts the credits.
//   explicit sync  the hart edits the entries before the NEO sees them: per NEO in rotation it reserves a whole
//                  block, reads it with the user transaction id, barriers, zeroes what must be zero, pushes. When
//                  both rings are filled here (a matrix product: `fill_both`) a chunk's two blocks share one
//                  barrier and one edits_done, and a tile's zero runs are one iDMA batch (`ZeroBatch`).
//                  Used (a) when K is not a multiple of 32: the last K tile's padding is zeroed in both operands,
//                  so it adds nothing to a sum whatever the tile padding holds; (b) for in0 of a matrix-vector
//                  product, whose row tiles the hart assembles.
//                  An MX operand's tile is its block scales and then its elements, `bits0` / `bits1` bits each: an
//                  element of zero bits is zero under any scale, so the padding is zeroed by element as for
//                  bfloat16 / float32 (a 4- or 2-bit run starting mid-byte masks that byte), the scales untouched;
//                  a vector's row moved into row h carries its blocks' scales with it.
//
// Rounding (in0_round / in1_round: a float32 operand under a 16-bit DEST with an exponential activation,
// matmul_program_artifacts.rounds_to_nearest): tt-metal's JIT unpacks a Float32 ring to Float16_b there by truncation,
// a -0.57% magnitude bias on standard-normal products. The ring is filled with explicit sync, and once its block has
// landed (and any K padding is zeroed) the hart rounds each tile to nearest bfloat16, ties away from zero, in place
// (still float32): the unpacker's truncation then keeps the rounded value. No kernel-library helper converts formats
// on a data-movement core, and Metal 2.0's UnpackMode has no rounding source under a 16-bit DEST.
//
// Resident shards (in0_resident / in1_resident): a's height shard (its unit rows, all K) or b's width shard (all K,
// its unit columns) on this cluster is the ring itself: nothing is read for it; the hart credits the whole shard once.
//
// transpose_a: a is stored [..., K, M]. The product's tile (m, k) of a is then a's stored tile (k, m) of
// the same matrix (`a_page`), read as stored: a matrix product's compute kernel transposes it (in0 is SrcB, which the
// matmul unpacker cannot transpose), and a matrix-vector product's stored tile is already the transpose its in1 needs.
// K then runs along a tile's rows, so the last K tile's padding is zeroed by rows.
//
// Broadcast: a result image is a pair of matrices, a's and b's, through the per-dimension broadcast
// index map of matmul_program_artifacts.image_map (`image_of`): one b for a batch of a (folded into M, one image),
// a batch of pairs, one a for a batch of b (a's stride 0) and torch's two-sided broadcast alike.
//
// Row-major operands (in0_rm / in1_rm): an operand's page is one of its rows, and the ring takes tiles.
// The page ids above are still counted in the stored matrix's tile grid (ht x wt tiles a matrix), and `read_tile`
// gathers stored tile (tr, tc) of matrix q from rows q * rows + tr * 32 + r: per row, each face's 16 elements are
// one transfer from the row's column tc * 32 (+ 16) into the face row's place (64 a tile; the tile layout is the
// ring's, so the math is the tile path's). Rows past the matrix and face rows past its columns are not read: what
// the ring holds there reaches only the result's padding, except K's padding, which is zeroed as for tile layout
// (the face row the last column ends in is read whole, and zeroed past it).
//
// Tilized row-major operands (in0_tilize / in1_tilize: a matrix product's row-major operand read as stored): the
// ring takes rows, not tiles. An entry is one tile row of the NEO's chunk, 32 rows of the chunk's width
// (a: kb tiles, b: sn tiles) one after the other, and each of its rows is ONE transfer from the operand's row (its
// columns c0 ... of the chunk, contiguous in the row's page), instead of 2 x kb (2 x sn) face rows: `read_rows`. The
// NEO tilizes each entry (matmul_compute.cpp, STAGE_TILIZE). Rows past a matrix are not read (they reach only the
// result's padding). K's padding is zeroed in the rows: a's last K tile per row past its last column (one iDMA zero a
// row), b's rows past K as one run of the entry.
//
// transpose_b: b is stored [..., N, K]. The product's tile (k, n) of b is b's stored tile (n, k) of the same matrix
// (`b_page`: the strides of b's tile rows and columns swap), which the matmul unpacker transposes (in1 is SrcA).
// K then runs along the stored tile's columns, so the last K tile's padding is zeroed by columns.

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace {

constexpr uint32_t FACE = 16;          // a 32 x 32 tile is four 16 x 16 faces, rows contiguous within a face
constexpr uint32_t FACE_ELEMS = FACE * FACE;
constexpr uint32_t MX_BLOCK = 32;      // elements under one scale of an MX format

// Zero `bytes` at `offset` of the reserved block with the iDMA (no alignment needed on Quasar). The hart's own
// stores to the uncached L1 alias cost far more on this part, so a ragged product's K padding is not masked with a
// store loop. Complete at edits_done().
template <typename Ring>
inline void zero_run(const Noc& noc, const Ring& ring, uint32_t offset, uint32_t bytes) {
    noc.async_write_zeros(ring, bytes, {.offset_bytes = offset});
}

// The runs of one tile's padding as one batch of iDMA zeroes. async_write_zeros programs cmdbuf 0 into the iDMA's
// zero mode (seven register writes) and issues; cmdbuf 0 stays in that mode until write_zeros_l1_barrier
// (edits_done), and no other cmdbuf-0 operation may come between the two (the API's own rule, noc.h), so every
// further run of the batch re-programs only its destination and length and issues. A's last K tile is 34 runs (its
// padding columns: a run a face row), and the full setup for each of them is a large share of a ragged attention
// product's time (1x12x197x197 . 197x64).
struct ZeroBatch {
    const Noc& noc;
    bool armed = false;
    template <typename Ring>
    inline void run(const Ring& ring, uint32_t offset, uint32_t bytes) {
        if (bytes == 0) {
            return;
        }
#if defined(ARCH_QUASAR) && !defined(NOC_API_V1)
        if (armed) {
            overlay::set_dest_cmdbuf_0(ring.get_write_ptr() - MEM_L1_UNCACHED_BASE + offset);  // the cached view, as noc.h
            overlay::set_len_cmdbuf_0(bytes);
            overlay::issue_cmdbuf_0();
            return;
        }
#endif
        noc.async_write_zeros(ring, bytes, {.offset_bytes = offset});
        armed = true;
    }
};

// A tile the reader edits is `hdr` bytes (an MX format's block scales; 0 for bfloat16 / float32) followed by its
// 32 x 32 elements of `bits` bits each, in face order, packed LSB first. Element e starts at bit e * bits after the
// header. Every face row (16 elements, >= 32 bits) starts on a byte; for 4- and 2-bit elements a run that starts
// inside a face row may start inside a byte.
template <uint32_t bits, uint32_t hdr>
constexpr uint32_t elem_byte(uint32_t e) {
    return hdr + e * bits / 8;
}

// Zero elements [e0, e0 + n) of the tile at `offset`, a run that ends on a face row's end (so on a byte). A first
// byte the run shares with the elements before it (4- and 2-bit formats) is masked by this hart through the ring's
// uncached alias, keeping its low bits; the rest is the iDMA's (`zero_run`). Disjoint bytes: no ordering between
// the two, and the store lands before the entries are posted (`edits_done`).
template <uint32_t bits, uint32_t hdr, typename Ring>
inline void zero_elems(ZeroBatch& zero, const Ring& ring, uint32_t offset, uint32_t e0, uint32_t n) {
    uint32_t first_bit = e0 * bits;
    const uint32_t end_bit = (e0 + n) * bits;
    if constexpr (bits < 8) {
        if (first_bit % 8 != 0) {
            volatile uint8_t* byte = reinterpret_cast<volatile uint8_t*>(ring.get_write_ptr() + offset + hdr +
                                                                         first_bit / 8);
            *byte = *byte & static_cast<uint8_t>((1u << (first_bit % 8)) - 1u);
            first_bit += 8 - first_bit % 8;
        }
    }
    if (end_bit > first_bit) {
        zero.run(ring, offset + hdr + first_bit / 8, (end_bit - first_bit) / 8);
    }
}

// Zero columns >= valid of the tile at `offset` (a's last K tile: K runs along its columns).
template <uint32_t bits, uint32_t hdr, typename Ring>
inline void zero_columns(const Noc& noc, const Ring& ring, uint32_t offset, uint32_t valid) {
    ZeroBatch zero{noc};
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t c0 = (f & 1u) * FACE;
        if (valid >= c0 + FACE) {
            continue;
        }
        const uint32_t first = valid > c0 ? valid - c0 : 0;
        if (first == 0) {
            zero.run(ring, offset + elem_byte<bits, hdr>(f * FACE_ELEMS), FACE_ELEMS * bits / 8);
            continue;
        }
        for (uint32_t r = 0; r < FACE; ++r) {
            zero_elems<bits, hdr>(zero, ring, offset, f * FACE_ELEMS + r * FACE + first, FACE - first);
        }
    }
}

// Zero rows >= valid of the tile at `offset` (b's last K tile: K runs along its rows). Whole face rows: bytes.
template <uint32_t bits, uint32_t hdr, typename Ring>
inline void zero_rows(const Noc& noc, const Ring& ring, uint32_t offset, uint32_t valid) {
    ZeroBatch zero{noc};
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t r0 = (f >> 1) * FACE;
        if (valid >= r0 + FACE) {
            continue;
        }
        const uint32_t first = valid > r0 ? valid - r0 : 0;
        zero.run(ring, offset + elem_byte<bits, hdr>(f * FACE_ELEMS + first * FACE), (FACE - first) * FACE * bits / 8);
    }
}

// Zero the elements of row `row` at columns >= valid (a vector row tile's K padding).
template <uint32_t bits, uint32_t hdr, typename Ring>
inline void zero_row_tail(const Noc& noc, const Ring& ring, uint32_t offset, uint32_t row, uint32_t valid) {
    ZeroBatch zero{noc};
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t c0 = c * FACE;
        if (valid >= c0 + FACE) {
            continue;
        }
        const uint32_t first = valid > c0 ? valid - c0 : 0;
        const uint32_t face = (row / FACE) * 2 + c;
        zero_elems<bits, hdr>(zero, ring, offset, face * FACE_ELEMS + (row % FACE) * FACE + first, FACE - first);
    }
}

// A row-major operand as the reader gathers its stored tiles (matmul_program_artifacts.row_major_gather): its
// logical rows per stored matrix and columns, a stored matrix's tile rows and columns, bytes per element.
template <bool On, uint32_t Rows, uint32_t Cols, uint32_t Ht, uint32_t Wt, uint32_t ElemBytes>
struct RowMajor {
    static constexpr bool on = On;
    static constexpr uint32_t rows = Rows;
    static constexpr uint32_t cols = Cols;
    static constexpr uint32_t ht = Ht;
    static constexpr uint32_t wt = Wt;
    static constexpr uint32_t elem_bytes = ElemBytes;
};

constexpr NocOptVals USER_TXN = {.trid = 0};

// Read stored tile `page` of an operand into the ring entry at `offset` (explicit sync: under the user transaction
// id, completed by the caller's barrier). Tile layout: the page. Row-major (`rm.on`): the tile is gathered from the
// operand's rows, one face row (16 elements) a transfer, rows and face rows past the matrix skipped (see the top).
template <typename rm, typename Accessor, typename Ring>
inline void read_tile(const Noc& noc, const Accessor& acc, const Ring& ring, uint32_t tile_bytes, uint32_t page,
                      uint32_t offset) {
    if constexpr (!rm::on) {
        noc.async_read<NocOptions::TXN_ID>(acc, ring, tile_bytes, {.page_id = page}, {.offset_bytes = offset},
                                           USER_TXN);
    } else {
        constexpr uint32_t matrix_tiles = rm::ht * rm::wt;
        constexpr uint32_t face_row_bytes = FACE * rm::elem_bytes;
        const uint32_t q = page / matrix_tiles;
        const uint32_t tr = (page % matrix_tiles) / rm::wt;
        const uint32_t c0 = (page % rm::wt) * 32;
        const uint32_t r0 = tr * 32;
        const uint32_t rows = rm::rows - r0 < 32 ? rm::rows - r0 : 32;
        const uint32_t halves = c0 + FACE < rm::cols ? 2 : 1;
        const uint32_t first_row = q * rm::rows + r0;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t h = 0; h < halves; ++h) {
                const uint32_t face = (r / FACE) * 2 + h;
                noc.async_read<NocOptions::TXN_ID>(
                    acc, ring, face_row_bytes, {.page_id = first_row + r, .offset_bytes = (c0 + h * FACE) * rm::elem_bytes},
                    {.offset_bytes = offset + (face * FACE_ELEMS + (r % FACE) * FACE) * rm::elem_bytes}, USER_TXN);
            }
        }
    }
}

// Read stored tile row (tr, columns from tile tc) of a row-major operand, `width` tiles wide, into the entry at
// `offset` as rows (STAGE_TILIZE): one transfer a row, of its columns in the chunk rounded up to a face row (the
// last one is read whole, as read_tile does: the aligned page holds it). Returns the rows read (those of the matrix);
// the caller zeroes K's padding. `page` is the stored tile's id in the matrix's tile grid (as for tile layout).
template <typename rm, uint32_t width, typename Accessor, typename Ring>
inline uint32_t read_rows(const Noc& noc, const Accessor& acc, const Ring& ring, uint32_t page, uint32_t offset) {
    constexpr uint32_t matrix_tiles = rm::ht * rm::wt;
    constexpr uint32_t row_bytes = width * 32 * rm::elem_bytes;
    const uint32_t q = page / matrix_tiles;
    const uint32_t r0 = ((page % matrix_tiles) / rm::wt) * 32;
    const uint32_t c0 = (page % rm::wt) * 32;
    const uint32_t rows = rm::rows - r0 < 32 ? rm::rows - r0 : 32;
    const uint32_t cols = rm::cols - c0 < width * 32 ? rm::cols - c0 : width * 32;
    const uint32_t bytes = (cols + FACE - 1) / FACE * FACE * rm::elem_bytes;
    const uint32_t first_row = q * rm::rows + r0;
    // Rows `contiguous_page_stride()` page ids apart sit one aligned page apart in memory (a bank's run): the
    // accessor maps a run's first row only, and the others step its address, which is faster than an accessor lookup
    // a row and than the stateful read API re-armed per run.
    const uint32_t lanes = acc.contiguous_page_stride();
    const uint32_t step = acc.get_aligned_page_size();
    const auto ep = PrecomposedUnicastEndpoint{};
    for (uint32_t lane = 0; lane < lanes && lane < rows; ++lane) {
        for (uint32_t r = lane; r < rows;) {
            const uint32_t page = first_row + r;
            uint64_t addr = acc.get_noc_addr(page, c0 * rm::elem_bytes);
            const uint32_t run = acc.num_contiguous_pages(page, first_row + rows);
            for (uint32_t j = 0; j < run; ++j, r += lanes, addr += step) {
                noc.async_read<NocOptions::TXN_ID>(ep, ring, bytes, {.noc_addr = addr},
                                                   {.offset_bytes = offset + r * row_bytes}, USER_TXN);
            }
        }
    }
    return rows;
}

// The iDMA zeroes land before the entries are posted to a NEO.
inline void edits_done(const Noc& noc) {
    noc.write_zeros_l1_barrier();
    asm volatile("fence" ::: "memory");  // a masked byte (zero_elems) lands before the entries are posted
}

#if defined(ARCH_QUASAR)
constexpr uint32_t UNCACHED_OFFSET = MEM_L1_UNCACHED_BASE;  // DataflowBuffer::get_write_ptr()'s alias
#else
constexpr uint32_t UNCACHED_OFFSET = 0;
#endif

// Round `bytes` of float32 values at `addr` (the cached alias) to nearest bfloat16, ties away from zero: 0x8000 is
// added to each value's magnitude bits, and the unpacker then keeps the high half (its truncation; the low half is
// left as the add leaves it). One 64-bit add rounds two values: only a low value of 0xFFFF8000 or above (a negative
// NaN, which the op leaves unspecified) carries into its neighbour. The loop is bound by the hart's instruction count
// (the cache maintenance is a small part of it), so it is unrolled, ROUND_UNROLL words an iteration, and carries no
// tie bit and no mask: ties to even takes several times longer. Through the data cache: invalidated on acquire,
// flushed with a fence on release, before the entries are posted (uncached stores are much slower). Entries are 16-B
// aligned, a whole number of 64-B lines.
constexpr uint32_t ROUND_UNROLL = 8;
inline void round_run(uint32_t addr, uint32_t bytes) {
    constexpr uint64_t half = 0x0000800000008000ull;
    const auto mem = CoreLocalMem<uint64_t>(addr);
    auto lock = mem.scoped_lock(bytes / sizeof(uint64_t));
    uint64_t* w = reinterpret_cast<uint64_t*>(&mem[0]);
    uint64_t* const end = w + bytes / sizeof(uint64_t);
    for (; w < end; w += ROUND_UNROLL) {
        uint64_t x[ROUND_UNROLL];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < ROUND_UNROLL; ++i) {
            x[i] = w[i];
        }
#pragma GCC unroll 8
        for (uint32_t i = 0; i < ROUND_UNROLL; ++i) {
            w[i] = x[i] + half;
        }
    }
}

// Round the `entries` reserved entries of a ring: one run when they are contiguous (one NEO a ring), else one per
// entry (a STRIDED ring interleaves the NEOs' entries).
template <typename Ring>
inline void round_block(const Ring& ring, uint32_t entries) {
    const uint32_t stride = ring.get_stride_size();
    const uint32_t tile_bytes = ring.get_entry_size();
    const uint32_t base = ring.get_write_ptr() - UNCACHED_OFFSET;
    if (stride == tile_bytes) {
        round_run(base, entries * tile_bytes);
        return;
    }
    for (uint32_t e = 0; e < entries; ++e) {
        round_run(base + e * stride, tile_bytes);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    const uint32_t first_unit = get_arg(args::first_unit);
    // K split across clusters (SPLIT_K): the first K tile of this cluster's slice; its num_k_blocks chunks follow.
    // Without a split it is the constant 0: reading it at run time costs every call that has no split, so the
    // argument exists only on the split's path.
#if defined(SPLIT_K)
    const uint32_t k_begin = get_arg(args::k_begin);
#else
    constexpr uint32_t k_begin = 0;
#endif
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t sm = get_arg(args::sub_block_m);
    constexpr uint32_t sn = get_arg(args::sub_block_n);
    constexpr uint32_t kb = get_arg(args::k_block_tiles);
    constexpr uint32_t num_k_blocks = get_arg(args::num_k_blocks);
    constexpr uint32_t m_blocks = get_arg(args::m_blocks);
    constexpr uint32_t n_blocks = get_arg(args::n_blocks);
    constexpr uint32_t Mt = get_arg(args::Mt);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Nt = get_arg(args::Nt);
    constexpr uint32_t b_image_tiles = get_arg(args::b_image_tiles);
    constexpr bool in0_explicit = get_arg(args::in0_explicit) != 0;
    constexpr bool in1_explicit = get_arg(args::in1_explicit) != 0;
    constexpr uint32_t k_tail = get_arg(args::k_tail);  // valid elements of the last K tile; 0: all 32
    constexpr uint32_t a_kt = get_arg(args::a_kt);      // K tiles of a
    constexpr uint32_t a_mt = get_arg(args::a_mt);      // M tiles of one matrix of a
    constexpr uint32_t mv_rows = get_arg(args::mv_rows);      // matrix-vector: rows h per output row block; 0: matrix
    constexpr uint32_t mv_height = get_arg(args::mv_height);  // matrix-vector: H, a's dim -3
    // The tiles the reader edits: bits per element and header bytes (an MX format's scales) of each ring's tiles.
    constexpr uint32_t bits0 = get_arg(args::in0_elem_bits);
    constexpr uint32_t hdr0 = get_arg(args::in0_header_bytes);
    constexpr uint32_t bits1 = get_arg(args::in1_elem_bits);
    constexpr uint32_t hdr1 = get_arg(args::in1_header_bytes);
#if defined(B_FIRST)
    constexpr bool b_first = true;  // a chunk's b reads (DRAM) before its a reads (L1)
#else
    constexpr bool b_first = false;
#endif
    constexpr bool round_in0 = get_arg(args::in0_round) != 0;  // float32 tiles rounded to nearest bfloat16
    constexpr bool round_in1 = get_arg(args::in1_round) != 0;
    static_assert((!round_in0 || in0_explicit) && (!round_in1 || in1_explicit), "a rounded ring is filled here");
    constexpr bool shared = get_arg(args::shared) != 0;      // the shared regime: union strips into ALL rings
    constexpr uint32_t rm = get_arg(args::round_m);          // units of a round along M (shared; 1 per-NEO)
    constexpr uint32_t rn = get_arg(args::round_n);          // units of a round along N (shared; 1 per-NEO)
    constexpr uint32_t bmg = get_arg(args::block_m_groups);  // rounds of a block along M (here: of an image)
    constexpr uint32_t bng = get_arg(args::block_n_groups);  // rounds of a block along N
    constexpr bool transpose_a = get_arg(args::transpose_a) != 0;  // a stored [..., K, M]
    constexpr bool transpose_b = get_arg(args::transpose_b) != 0;  // b stored [..., N, K]
    // Resident shards: the tiles of a's / b's shard on this cluster when its ring is that shard (0: streamed). Nothing
    // is read for a resident operand; this hart credits its whole shard once (explicit sync), and the NEO indexes it.
    constexpr uint32_t in0_resident = get_arg(args::in0_resident);
    constexpr uint32_t in1_resident = get_arg(args::in1_resident);
    // Row-major operands: each ring's tiles gathered from its operand's rows (read_tile).
    using rm0 = RowMajor<get_arg(args::in0_rm) != 0, get_arg(args::in0_rows), get_arg(args::in0_cols),
                         get_arg(args::in0_ht), get_arg(args::in0_wt), get_arg(args::in0_elem_bytes)>;
    using rm1 = RowMajor<get_arg(args::in1_rm) != 0, get_arg(args::in1_rows), get_arg(args::in1_cols),
                         get_arg(args::in1_ht), get_arg(args::in1_wt), get_arg(args::in1_elem_bytes)>;
    static_assert((!rm0::on || in0_explicit) && (!rm1::on || in1_explicit), "a gathered ring is filled here");
    // STAGE_TILIZE: the ring takes rows of the row-major operand, a tile row of the chunk an entry.
    constexpr bool tilize0 = get_arg(args::in0_tilize) != 0;
    constexpr bool tilize1 = get_arg(args::in1_tilize) != 0;
    static_assert((!tilize0 || rm0::on) && (!tilize1 || rm1::on), "a tilized ring is a row-major operand's");
    static_assert(!(tilize0 && (transpose_a || mv_rows != 0)) && !(tilize1 && transpose_b),
                  "a tilized operand is a matrix product's, read as stored");
    // The image map (matmul_program_artifacts.image_map): image_dims slots, innermost first.
    constexpr uint32_t image_dims = get_arg(args::image_dims);
    static constexpr uint32_t image_ext[4] = {get_arg(args::image_ext0), get_arg(args::image_ext1), get_arg(args::image_ext2),
                                       get_arg(args::image_ext3)};
    static constexpr uint32_t image_a[4] = {get_arg(args::image_a0), get_arg(args::image_a1), get_arg(args::image_a2),
                                     get_arg(args::image_a3)};
    static constexpr uint32_t image_b[4] = {get_arg(args::image_b0), get_arg(args::image_b1), get_arg(args::image_b2),
                                     get_arg(args::image_b3)};
    static_assert(image_dims <= 4, "the image map has four slots");
    constexpr bool vector = mv_rows != 0;
    static_assert(!(vector && transpose_b), "a vector b has no transpose");
    static_assert(
        (in0_resident == 0 && in1_resident == 0) ||
            (R == 1 && C == 1 && !shared && !vector && !in0_explicit && !transpose_a),
        "resident shards are consumed on plan (1, 1, 1), a matrix product of a as stored");
    // b's pages: the product's tile (k, n) of a matrix of b is at k * b_row_stride + n * b_col_stride from it.
    constexpr uint32_t b_row_stride = transpose_b ? 1 : Nt;
    constexpr uint32_t b_col_stride = transpose_b ? Kt : 1;
    constexpr uint32_t group = shared ? 1 : C / R;  // NEOs this hart feeds (per-NEO regime)
    static_assert(shared || C % R == 0, "a reader hart must always feed the same NEOs");
    static_assert(shared || (rm == 1 && rn == 1), "per-NEO units are single");
    static_assert(
        !shared || (rm * rn == C && !vector && !in0_explicit && !in1_explicit),
        "shared: a round of C units, a matrix product, implicit-sync rings");
    static_assert(!vector || sm == 1, "a matrix-vector unit spans one row block");
    static_assert(!vector || in0_explicit || mv_rows == 1, "row tiles of a vector with H > 1 are built here");
    static_assert(!vector || mv_rows * a_kt == Kt, "a matrix-vector reduction step is a pair (h, kt)");

    const uint32_t p = get_my_thread_id();
    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster

    DataflowBuffer in0(dfb::in0_tiles);
    DataflowBuffer in1(dfb::in1_tiles);
    Noc noc;
    const auto acc_a = TensorAccessor(tensor::a);
    const auto acc_b = TensorAccessor(tensor::b);
    constexpr NocOptVals user_txn = {.trid = 0};
    if constexpr (in0_resident != 0) {
        in0.reserve_back(in0_resident);
        in0.push_back(in0_resident);
    }
    if constexpr (in1_resident != 0) {
        in1.reserve_back(in1_resident);
        in1.push_back(in1_resident);
    }

    // A unit's operand strips: matrix: the first tile row of its A strip in the product's M (image * Mt + row block)
    // and the first tile of its B strip (k = 0, column n0); matrix-vector: the first row of a (image * H + row
    // block * 32) and the first column tile of its block.
    struct Strips {
        uint32_t a_base;
        uint32_t b_base;
        uint32_t row0;
    };
    // (a's matrix, b's matrix) of result image `image`: its digits in the map's mixed radix, each weighted by the
    // operand's stride (0 where it broadcasts). No map (b one matrix, folded; a matrix-vector product): the image.
    struct Images {
        uint32_t a;
        uint32_t b;
    };
    auto image_of = [](uint32_t image) __attribute__((always_inline)) {
        if constexpr (image_dims == 0) {
            return Images{image, image};
        } else {
            Images m{0, 0};
            uint32_t rest = image;
#pragma GCC unroll 4
            for (uint32_t j = 0; j < image_dims; ++j) {
                const uint32_t digit = j + 1 == image_dims ? rest : rest % image_ext[j];
                rest = j + 1 == image_dims ? 0 : rest / image_ext[j];
                m.a += digit * image_a[j];
                m.b += digit * image_b[j];
            }
            return m;
        }
    };
    // Units are numbered in groups of rm x rn (a round in the shared regime, one unit in the per-NEO one), groups in
    // blocks of bmg x bng (an image here; the multicast regime's strip readers walk a cluster's block), both
    // M-fastest, blocks M-fastest, then N, then the image; unit t of a group sits at row t % rm, column t / rm of it
    // (matmul_program_artifacts.unit_origin).
    auto origin_of = [&](uint32_t unit) __attribute__((always_inline)) {
        const uint32_t g = unit / (rm * rn);
        const uint32_t t = unit % (rm * rn);
        constexpr uint32_t gm_blocks = m_blocks / rm;
        constexpr uint32_t gn_blocks = n_blocks / rn;
        // Rounds in blocks of bmg x bng (one block per image).
        const uint32_t block = g / (bmg * bng);
        const uint32_t in_block = g % (bmg * bng);
        const uint32_t mb = ((block % (gm_blocks / bmg)) * bmg + in_block % bmg) * rm + t % rm;
        const uint32_t nb = (((block / (gm_blocks / bmg)) % (gn_blocks / bng)) * bng + in_block / bmg) * rn + t / rm;
        const uint32_t image = block / ((gm_blocks / bmg) * (gn_blocks / bng));
        if constexpr (vector) {
            return Strips{image * mv_height, nb * sn, mb * 32};
        } else {
            const Images m = image_of(image);
            return Strips{m.a * Mt + mb * sm, m.b * b_image_tiles + nb * sn * b_col_stride, 0};
        }
    };
    auto strips_of = [&](uint32_t neo, uint32_t round) __attribute__((always_inline)) {
        const uint32_t local = round * C + neo;
        return origin_of(first_unit + (local < num_units ? local : round * C));
    };
    // Page of the product's a tile (tile row r of M, K tile k): a's tile (r, k), or (transpose_a) the stored tile
    // (k, r % a_mt) of r's matrix. Rows of several matrices of a fold into M (broadcast_b), a_mt to a matrix.
    auto a_page = [](uint32_t r, uint32_t k) __attribute__((always_inline)) {
        if constexpr (transpose_a) {
            return (r / a_mt) * a_mt * Kt + k * a_mt + r % a_mt;
        } else {
            return r * Kt + k;
        }
    };
    // Page of the product's b tile (K tile k, column n) of the strip at `base` (b's tile, or its stored transpose).
    auto b_page = [](uint32_t base, uint32_t k, uint32_t n) __attribute__((always_inline)) {
        return base + k * b_row_stride + n * b_col_stride;
    };
    // Page of in1 tile (step kk, column n): b's tile, or (matrix-vector) a's tile of row h, column tile n, K tile kt.
    auto in1_page = [&](const Strips& u, uint32_t kk, uint32_t n) __attribute__((always_inline)) {
        if constexpr (vector) {
            const uint32_t h = kk / a_kt;
            const uint32_t row = u.row0 + h < mv_height ? u.row0 + h : 0;  // a padding row of V: any real tile
            if constexpr (transpose_a) {
                return ((u.a_base + row) * a_kt + kk % a_kt) * a_mt + u.b_base + n;
            } else {
                return ((u.a_base + row) * a_mt + u.b_base + n) * a_kt + kk % a_kt;
            }
        } else {
            return b_page(u.b_base, kk, n);
        }
    };
    auto last_k_tile = [](uint32_t kk) __attribute__((always_inline)) { return kk % a_kt == a_kt - 1; };

    // Explicit in0 block for one NEO: sm x kb tiles of a (matrix; K padding columns zeroed), or kb row tiles of
    // the vector (matrix-vector).
    auto fill_in0 = [&](const Strips& u, uint32_t k0) __attribute__((always_inline)) {
        const uint32_t stride = in0.get_stride_size();
        const uint32_t tile_bytes = in0.get_entry_size();
        in0.reserve_back(tilize0 ? sm : sm * kb);  // STAGE_TILIZE: an entry is a tile row of the chunk
        if constexpr (vector && mv_rows == 1) {
            // H = 1: the vector's own tile kt is V_0[kt] (row 0 = the vector; its other rows reach only the result's
            // padding rows). Read whole; here only because the last tile's K padding is zeroed.
            for (uint32_t k = 0; k < kb; ++k) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc_b, in0, tile_bytes, {.page_id = (k0 + k) % a_kt}, {.offset_bytes = k * stride}, user_txn);
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            if constexpr (k_tail != 0) {
                for (uint32_t k = 0; k < kb; ++k) {
                    if (last_k_tile(k0 + k)) {
                        zero_row_tail<bits0, hdr0>(noc, in0, k * stride, 0, k_tail);
                    }
                }
            }
        } else if constexpr (vector) {
            // V_h[kt]: a zero tile with the vector's 32 values (row 0 of its tile kt, two face rows) in row h. One
            // iDMA zero for the block when this NEO's entries are contiguous (C = 1), else one per tile. (Clearing
            // only the row a block's previous tile had, two 32-byte zeroes per tile, is slower.)
            if (stride == tile_bytes) {
                noc.async_write_zeros(in0, kb * tile_bytes, {.offset_bytes = 0});
            } else {
                for (uint32_t k = 0; k < kb; ++k) {
                    noc.async_write_zeros(in0, tile_bytes, {.offset_bytes = k * stride});
                }
            }
            noc.write_zeros_l1_barrier();
            for (uint32_t k = 0; k < kb; ++k) {
                const uint32_t h = (k0 + k) / a_kt;
                if (u.row0 + h >= mv_height) {
                    continue;  // a padding row of the result: V stays zero
                }
                const uint32_t kt = (k0 + k) % a_kt;
                for (uint32_t c = 0; c < 2; ++c) {
                    const uint32_t face = (h / FACE) * 2 + c;
                    noc.async_read<NocOptions::TXN_ID>(
                        acc_b, in0, FACE * bits0 / 8, {.page_id = kt, .offset_bytes = elem_byte<bits0, hdr0>(c * FACE_ELEMS)},
                        {.offset_bytes = k * stride + elem_byte<bits0, hdr0>(face * FACE_ELEMS + (h % FACE) * FACE)},
                        user_txn);
                }
                if constexpr (hdr0 != 0) {
                    // An MX vector: its tile's scales too (fixed up below).
                    noc.async_read<NocOptions::TXN_ID>(acc_b, in0, hdr0, {.page_id = kt}, {.offset_bytes = k * stride},
                                                       user_txn);
                }
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            if constexpr (hdr0 != 0) {
                // An MX block is 32 consecutive elements in face order (two face rows) under one scale byte. The
                // vector's face row 0 of face c is block c * 8 of its tile; in V_h it is face (h / 16) * 2 + c, row
                // h % 16. Move each block's scale to where its elements now are and clear the rest (their elements are
                // zero, and a NaN scale would make them NaN). Through the ring's uncached alias, as zero_elems.
                constexpr uint32_t blocks_per_face = FACE_ELEMS / MX_BLOCK;
                for (uint32_t k = 0; k < kb; ++k) {
                    const uint32_t h = (k0 + k) / a_kt;
                    if (u.row0 + h >= mv_height) {
                        continue;
                    }
                    volatile uint8_t* scales = reinterpret_cast<volatile uint8_t*>(in0.get_write_ptr() + k * stride);
                    const uint8_t s0 = scales[0], s1 = scales[blocks_per_face];
                    volatile uint32_t* words = reinterpret_cast<volatile uint32_t*>(scales);
                    for (uint32_t w = 0; w < hdr0 / 4; ++w) {
                        words[w] = 0;
                    }
                    const uint32_t row_block = (h % FACE) * FACE / MX_BLOCK;
                    scales[((h / FACE) * 2) * blocks_per_face + row_block] = s0;
                    scales[((h / FACE) * 2 + 1) * blocks_per_face + row_block] = s1;
                }
            }
            if constexpr (k_tail != 0) {
                for (uint32_t k = 0; k < kb; ++k) {
                    if (last_k_tile(k0 + k)) {
                        zero_row_tail<bits0, hdr0>(noc, in0, k * stride, (k0 + k) / a_kt, k_tail);
                    }
                }
            }
        } else if constexpr (tilize0) {
            // sm entries, each a tile row of a: 32 rows of the chunk's kb tiles (read_rows). The chunk that holds the
            // last K tile zeroes each row past K (k_tail elements of its last tile).
            for (uint32_t i = 0; i < sm; ++i) {
                const uint32_t rows = read_rows<rm0, kb>(noc, acc_a, in0, a_page(u.a_base + i, k0), i * stride);
                if constexpr (k_tail != 0) {
                    if (last_k_tile(k0 + kb - 1)) {
                        constexpr uint32_t valid = (kb - 1) * 32 + k_tail;
                        ZeroBatch zero{noc};
                        for (uint32_t r = 0; r < rows; ++r) {
                            zero.run(in0, i * stride + (r * kb * 32 + valid) * rm0::elem_bytes,
                                     (32 - k_tail) * rm0::elem_bytes);
                        }
                    }
                }
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            edits_done(noc);
            if constexpr (round_in0) {
                round_block(in0, sm);
            }
            in0.push_back(sm);
            return;
        } else {
            for (uint32_t i = 0; i < sm; ++i) {
                for (uint32_t k = 0; k < kb; ++k) {
                    read_tile<rm0>(noc, acc_a, in0, tile_bytes, a_page(u.a_base + i, k0 + k), (i * kb + k) * stride);
                }
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            if constexpr (k_tail != 0) {
                for (uint32_t k = 0; k < kb; ++k) {
                    if (last_k_tile(k0 + k)) {
                        for (uint32_t i = 0; i < sm; ++i) {
                            if constexpr (transpose_a) {
                                zero_rows<bits0, hdr0>(noc, in0, (i * kb + k) * stride, k_tail);
                            } else {
                                zero_columns<bits0, hdr0>(noc, in0, (i * kb + k) * stride, k_tail);
                            }
                        }
                    }
                }
            }
        }
        edits_done(noc);
        if constexpr (round_in0) {
            round_block(in0, sm * kb);
        }
        in0.push_back(sm * kb);
    };

    // Explicit in1 block for one NEO: kb x sn tiles, the last K tile's padding zeroed (rows of b; columns of a's
    // tile for a matrix-vector product, before the unpacker transposes it; rows of a transposed a's stored tile;
    // columns of a transposed b's stored tile).
    auto fill_in1 = [&](const Strips& u, uint32_t k0) __attribute__((always_inline)) {
        const uint32_t stride = in1.get_stride_size();
        const uint32_t tile_bytes = in1.get_entry_size();
        if constexpr (tilize1) {
            // kb entries, each a tile row of b: 32 rows (K) of the unit's sn tiles (read_rows). In the last K tile
            // the rows past K are zeroed, one run of the entry.
            in1.reserve_back(kb);
            for (uint32_t k = 0; k < kb; ++k) {
                const uint32_t rows = read_rows<rm1, sn>(noc, acc_b, in1, in1_page(u, k0 + k, 0), k * stride);
                if constexpr (k_tail != 0) {
                    if (rows < 32 && last_k_tile(k0 + k)) {
                        constexpr uint32_t row_bytes = sn * 32 * rm1::elem_bytes;
                        zero_run(noc, in1, k * stride + rows * row_bytes, (32 - rows) * row_bytes);
                    }
                }
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            edits_done(noc);
            if constexpr (round_in1) {
                round_block(in1, kb);
            }
            in1.push_back(kb);
            return;
        }
        in1.reserve_back(kb * sn);
        for (uint32_t k = 0; k < kb; ++k) {
            for (uint32_t n = 0; n < sn; ++n) {
                const uint32_t page = in1_page(u, k0 + k, n);
                if constexpr (vector) {
                    noc.async_read<NocOptions::TXN_ID>(
                        acc_a, in1, tile_bytes, {.page_id = page}, {.offset_bytes = (k * sn + n) * stride}, user_txn);
                } else {
                    read_tile<rm1>(noc, acc_b, in1, tile_bytes, page, (k * sn + n) * stride);
                }
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        if constexpr (k_tail != 0) {
            for (uint32_t k = 0; k < kb; ++k) {
                if (last_k_tile(k0 + k)) {
                    for (uint32_t n = 0; n < sn; ++n) {
                        if constexpr (vector ? !transpose_a : transpose_b) {
                            zero_columns<bits1, hdr1>(noc, in1, (k * sn + n) * stride, k_tail);
                        } else {
                            zero_rows<bits1, hdr1>(noc, in1, (k * sn + n) * stride, k_tail);
                        }
                    }
                }
            }
        }
        edits_done(noc);
        if constexpr (round_in1) {
            round_block(in1, kb * sn);
        }
        in1.push_back(kb * sn);
    };

    // Both operands' explicit blocks for one NEO under ONE barrier (a matrix product whose rings are both filled
    // here: a ragged K, a rounded float32 pair, row-major gathers). Reserve both, read both, one barrier, zero both,
    // one edits_done, push both: the hart pays one DRAM round trip a chunk instead of two (in0's, then in1's). The
    // NEO pops both blocks of a chunk together, so holding in0's reservation while in1's is taken cannot stall.
    constexpr bool fused_explicit = in0_explicit && in1_explicit && !vector && !tilize0 && !tilize1 &&
                                    in0_resident == 0 && in1_resident == 0;
    auto fill_both = [&](const Strips& u, uint32_t k0) __attribute__((always_inline)) {
        const uint32_t stride0 = in0.get_stride_size();
        const uint32_t tile_bytes0 = in0.get_entry_size();
        const uint32_t stride1 = in1.get_stride_size();
        const uint32_t tile_bytes1 = in1.get_entry_size();
        in0.reserve_back(sm * kb);
        in1.reserve_back(kb * sn);
        for (uint32_t i = 0; i < sm; ++i) {
            for (uint32_t k = 0; k < kb; ++k) {
                read_tile<rm0>(noc, acc_a, in0, tile_bytes0, a_page(u.a_base + i, k0 + k), (i * kb + k) * stride0);
            }
        }
        for (uint32_t k = 0; k < kb; ++k) {
            for (uint32_t n = 0; n < sn; ++n) {
                read_tile<rm1>(noc, acc_b, in1, tile_bytes1, b_page(u.b_base, k0 + k, n), (k * sn + n) * stride1);
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        if constexpr (k_tail != 0) {
            for (uint32_t k = 0; k < kb; ++k) {
                if (last_k_tile(k0 + k)) {
                    for (uint32_t i = 0; i < sm; ++i) {
                        if constexpr (transpose_a) {
                            zero_rows<bits0, hdr0>(noc, in0, (i * kb + k) * stride0, k_tail);
                        } else {
                            zero_columns<bits0, hdr0>(noc, in0, (i * kb + k) * stride0, k_tail);
                        }
                    }
                    for (uint32_t n = 0; n < sn; ++n) {
                        if constexpr (transpose_b) {
                            zero_columns<bits1, hdr1>(noc, in1, (k * sn + n) * stride1, k_tail);
                        } else {
                            zero_rows<bits1, hdr1>(noc, in1, (k * sn + n) * stride1, k_tail);
                        }
                    }
                }
            }
        }
        edits_done(noc);
        if constexpr (round_in0) {
            round_block(in0, sm * kb);
        }
        if constexpr (round_in1) {
            round_block(in1, kb * sn);
        }
        in0.push_back(sm * kb);
        in1.push_back(kb * sn);
    };

    if constexpr (shared) {
        // Shared regime: the round's union strips start at its first unit's. Chunk j (round-major) belongs to hart
        // j % R.
        constexpr uint32_t a_rows = rm * sm;
        constexpr uint32_t b_cols = rn * sn;
        uint32_t j = 0;
        for (uint32_t round = 0; round < rounds; ++round) {
            const Strips u = origin_of(first_unit + round * C);
            for (uint32_t k_block = 0; k_block < num_k_blocks; ++k_block, ++j) {
                if (j % R != p) {
                    continue;
                }
                const uint32_t k0 = k_begin + k_block * kb;
                for (uint32_t i = 0; i < a_rows; ++i) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc.async_read<NocOptions::TXN_ID>(acc_a, in0, {.page_id = a_page(u.a_base + i, k0 + k)}, {});
                    }
                }
                for (uint32_t k = 0; k < kb; ++k) {
                    for (uint32_t n = 0; n < b_cols; ++n) {
                        noc.async_read<NocOptions::TXN_ID>(acc_b, in1, {.page_id = b_page(u.b_base, k0 + k, n)}, {});
                    }
                }
            }
        }
    } else {
        for (uint32_t round = 0; round < rounds; ++round) {
            Strips unit[group];
            for (uint32_t j = 0; j < group; ++j) {
                unit[j] = strips_of(p + j * R, round);
            }
            for (uint32_t k_block = 0; k_block < num_k_blocks; ++k_block) {
                const uint32_t k0 = k_begin + k_block * kb;
                if constexpr (fused_explicit) {
                    for (uint32_t j = 0; j < group; ++j) {
                        fill_both(unit[j], k0);
                    }
                    continue;
                }
                // B_FIRST: b streams from DRAM and a is read from L1, so a chunk's b reads go out first. With a
                // first, the DRAM would wait at the call's start while every reader issues its first chunk's a tiles
                // (a 1 x 64 chunk on Llama's decode product, 32 x 8192 x 2048).
                auto read_in0 = [&]() {
                    if constexpr (in0_resident != 0) {
                        // resident: a's rows are this cluster's shard
                    } else if constexpr (in0_explicit) {
                        for (uint32_t j = 0; j < group; ++j) {
                            fill_in0(unit[j], k0);
                        }
                    } else {
                        for (uint32_t i = 0; i < sm; ++i) {
                            for (uint32_t k = 0; k < kb; ++k) {
                                for (uint32_t j = 0; j < group; ++j) {
                                    if constexpr (vector) {  // H = 1: the vector's own tiles (fill_in0)
                                        noc.async_read<NocOptions::TXN_ID>(acc_b, in0, {.page_id = (k0 + k) % a_kt}, {});
                                    } else {
                                        noc.async_read<NocOptions::TXN_ID>(
                                            acc_a, in0, {.page_id = a_page(unit[j].a_base + i, k0 + k)}, {});
                                    }
                                }
                            }
                        }
                    }
                };
                auto read_in1 = [&]() {
                    if constexpr (in1_resident != 0) {
                        // resident: b's columns are this cluster's shard
                    } else if constexpr (in1_explicit) {
                        for (uint32_t j = 0; j < group; ++j) {
                            fill_in1(unit[j], k0);
                        }
                    } else {
                        for (uint32_t k = 0; k < kb; ++k) {
                            for (uint32_t n = 0; n < sn; ++n) {
                                for (uint32_t j = 0; j < group; ++j) {
                                    if constexpr (vector) {
                                        noc.async_read<NocOptions::TXN_ID>(
                                            acc_a, in1, {.page_id = in1_page(unit[j], k0 + k, n)}, {});
                                    } else {
                                        noc.async_read<NocOptions::TXN_ID>(
                                            acc_b, in1, {.page_id = in1_page(unit[j], k0 + k, n)}, {});
                                    }
                                }
                            }
                        }
                    }
                };
                if constexpr (b_first) {
                    read_in1();
                    read_in0();
                } else {
                    read_in0();
                    read_in1();
                }
            }
        }
    }
    // Hand the hart back with the user id in its tag register: the register is sticky, and a program that runs
    // next with untagged transfers would have them counted for one of our rings.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
