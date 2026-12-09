// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_compare reader (NCRISC, NoC0) — block operations `load_operand_block` and `expand_bcast_block` (tile_stream),
// `gather_row0_block` (row1_gather).
//
// Perf 2 (resident_stream_dm): resident source pieces take their own NoC chooser (`res_nocs`, CT 22-23) starting at a
// per-core phase (RT arg 5 + WALK_DIMS), so the one hot piece of an invariant operand alternates NoCs across cores;
// stream pages keep `piece_nocs` (CT 17-18). walk_linear steps only the stream operands' page ids: a resident operand
// in a linear program is invariant (page strides all 0), read once per core and resident for the core's whole run.
//
// This core owns a contiguous run of the output-tile walk (aten_compare_walk.hpp). Each operand reaches the output in
// one of two ways (a compile-time choice per operand, `*_expand`):
//
//   stream   (EXPAND_NONE — none / batch kinds): one operand page per output tile, pushed in block quanta into a
//            ring of cb_depth_blocks blocks. Bottom-edge tiles (the last tile-row of a partial output height) read
//            only their valid rows: the rest of the tile is padding, whose results the writer overwrites with zeros.
//   resident (EXPAND_ROWS / EXPAND_COLS / EXPAND_BOTH — row / col / scalar kinds): one expanded page per *run* of
//            consecutive output tiles that share the operand's page; compute pins it across the run and pops it when
//            the run ends (it detects run ends from the same walk, so both kernels count the same runs). Only the
//            valid source bytes are read (row 0 of faces 0-1; col 0 = faces 0 and 2, valid rows only; element (0,0)),
//            at their own offsets in the CB page (Blackhole DRAM reads need l1 % 64 == dram % 64; every piece starts
//            at a face boundary), then replicated in L1 by same-offset local NoC copies (expand_bcast_round). The
//            operand's padding (a poison) is never replicated into a valid output position.
//            bcast_in_compute (per operand, `*_l1_expand` == 0; Refinement 5): the compute's load broadcasts the page
//            (the library's UnaryBcast), so only the valid source bytes are read and nothing is expanded here.
//
// load_operand_block is pipelined over `read_ahead_blocks` blocks (catalog `trid_double_issue`): block k's reads
// (stream pages and broadcast source pieces alike) are tagged with NoC transaction id (k % read_ahead_blocks) + 1;
// once that many blocks are outstanding, the OLDEST is retired: its per-id barrier, then expand_bcast_block for the
// broadcast pages that start in it (local copies tagged with their own id, one barrier per expansion round for all
// of the block's pages), then the pushes. read_ahead_blocks = 1 is the plain "issue one block, one barrier, push"
// reader.
//
// row1_gather (gather_tiles != 0; the output has one row, so every output tile has one valid row): a block is one
// *working tile* (aten_compare_walk.hpp, walk_working_tile) of up to gather_tiles output tiles. gather_row0_block reads
// row 0 of each stream operand tile — two face-row pieces (faces 0 and 1), 16 x elem bytes each — into working-tile
// row j (faces 0-1 for j < 16 / gather_row_stride, faces 2-3 after; 2-byte holders use even face rows only, so each
// piece lands at its source offset mod 64), all on the block's transaction id; one page per block is pushed. A
// resident operand (expanded as a scalar: its (0, 0) element is every row's value) keeps one page per run, and a run
// only starts at a working tile's first row (the working tile ends where the run can). Rows past a short working
// tile's extent hold stale bytes: their results are never written.
// Split reads (noc1_share_num != 0, DM_DYNAMIC_NOC): num of every den row-0 pieces are read on the other NoC (the
// writer's, NoC1) — measured on Blackhole, a full grid of 64-B DRAM reads is bound by the request rate of each DRAM
// channel's NoC endpoint, and the two NoCs reach a channel through different endpoints. A block's other-NoC reads
// carry their own id, counted from the top of the id range down (the writer's NoC1 write ids count from 1 up).
//
// CB rings: a CB's write pointer only advances on push, so a page issued while earlier pages are still unpushed
// lands `pending` pages past get_write_ptr(), wrapped at the end of the CB region. Stream rings are block-aligned
// (every non-final block is block_tiles pages, the ragged block is the core's last); resident rings are page-granular
// (one page per run, pushed one page at a time: a CB's write pointer wraps only when a push lands exactly on the
// region's end) and sized read_ahead_blocks * block_tiles + 1 pages by the host, which covers every page in flight
// plus the one compute holds.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_compare/device/kernels/aten_compare_args.hpp"

namespace {

using aten_compare::TILE_DIM;
using aten_compare::WALK_DIMS;

// Expansion modes (the args header's EXPAND_*).
using aten_compare::EXPAND_ABSENT;
using aten_compare::EXPAND_BOTH;
using aten_compare::EXPAND_COLS;
using aten_compare::EXPAND_NONE;
using aten_compare::EXPAND_ROWS;

constexpr uint32_t FACE_DIM = 16;

// Tile geometry of an operand holder with ELEM bytes per element: four 16x16 faces, face-row-major.
template <uint32_t ELEM>
struct Faces {
    static constexpr uint32_t row_bytes = FACE_DIM * ELEM;
    static constexpr uint32_t face_bytes = FACE_DIM * row_bytes;
    static constexpr uint32_t tile_bytes = 4 * face_bytes;
    static constexpr uint32_t row_words = row_bytes / sizeof(uint32_t);
};

inline volatile tt_l1_ptr uint32_t* l1_words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// The element at `addr`, replicated into one 32-bit word (two 16-bit elements, or one 32-bit element).
template <uint32_t ELEM>
inline uint32_t element_word(uint32_t addr) {
    if constexpr (ELEM == 2) {
        const uint32_t v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)[0];
        return v | (v << 16);
    } else {
        static_assert(ELEM == 4, "aten_compare: operand holders are 2 or 4 bytes per element");
        return l1_words(addr)[0];
    }
}

// A same-core L1 -> L1 copy (offsets equal mod 16 by construction: faces are 512 / 1024 B apart).
template <uint32_t ELEM>
inline void local_copy(uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_async_read<Faces<ELEM>::tile_bytes>(get_noc_addr(src), dst, bytes);
}

// Split reads: spreads `num` of every `den` pieces evenly onto the other NoC (num == 0: none) — row1_gather's row-0
// pieces, a burst program's stream pages, and tile_stream's broadcast source pieces (their own chooser and phase).
template <uint32_t num, uint32_t den>
struct PieceNocs {
    uint32_t acc = 0;  // phase: a per-core start shifts which pieces take the other NoC
    FORCE_INLINE bool next_on_other() {
        if constexpr (num == 0) {
            return false;
        } else {
            acc += num;
            if (acc < den) {
                return false;
            }
            acc -= den;
            return true;
        }
    }
};

struct NoSplit {
    static constexpr bool next_on_other() { return false; }
};

// Read pieces of one DRAM page into `l1` at the same offsets: [0, first_bytes), then `parts` pieces of `part_bytes`
// at part_offset, part_offset + face_bytes, ... One noc_async_read call site per NoC (one-packet path: no piece exceeds
// a tile), so the per-tile loop stays small — the reader's runs are short and its code is re-fetched every tile.
// `split` picks the NoC per piece (NoSplit: this kernel's own).
template <uint32_t ELEM, typename Accessor, typename Split = NoSplit>
FORCE_INLINE void read_pieces(
    const Accessor& acc,
    uint32_t page,
    uint32_t l1,
    uint32_t first_bytes,
    uint32_t parts,
    uint32_t part_offset,
    uint32_t part_bytes,
    Split split = {}) {
    using F = Faces<ELEM>;
    uint32_t offset = 0;
    uint32_t bytes = first_bytes;
    for (uint32_t k = 0; k <= parts; ++k) {
#ifndef ATEN_COMPARE_ABLATE_DM
        if (split.next_on_other()) {
            constexpr uint8_t other_noc = 1 - noc_index;
            noc_async_read<F::tile_bytes>(acc.get_noc_addr(page, offset, other_noc), l1 + offset, bytes, other_noc);
        } else {
            noc_async_read<F::tile_bytes>(acc.get_noc_addr(page, offset), l1 + offset, bytes);
        }
#endif
        offset = part_offset + k * F::face_bytes;
        bytes = part_bytes;
    }
}

// One stream page, rows [0, valid_rows) only (valid_rows == 32: the whole page). Bottom-edge tiles: <= 16 valid rows
// are rows [0, valid_rows) of faces 0 and 1; more are faces 0-1 whole plus rows [0, valid_rows - 16) of faces 2 and 3.
// `split` picks the NoC per piece (split stream reads; NoSplit: this kernel's own).
template <uint32_t ELEM, typename Accessor, typename Split = NoSplit>
FORCE_INLINE void read_valid_rows(
    const Accessor& acc, uint32_t page, uint32_t l1, uint32_t valid_rows, Split split = {}) {
    using F = Faces<ELEM>;
    if (valid_rows >= TILE_DIM) {
        read_pieces<ELEM, Accessor, Split>(acc, page, l1, F::tile_bytes, 0, 0, 0, split);
    } else if (valid_rows <= FACE_DIM) {
        const uint32_t bytes = valid_rows * F::row_bytes;
        read_pieces<ELEM, Accessor, Split>(acc, page, l1, bytes, 1, F::face_bytes, bytes, split);
    } else {
        read_pieces<ELEM, Accessor, Split>(
            acc, page, l1, 2 * F::face_bytes, 2, 2 * F::face_bytes, (valid_rows - FACE_DIM) * F::row_bytes, split);
    }
}

// The valid source bytes of a broadcast page (see the file header), into `l1` at the same offsets; `split` spreads the
// pieces over both NoCs (split reads).
template <uint32_t MODE, uint32_t ELEM, typename Accessor, typename Split>
FORCE_INLINE void read_bcast_source(
    const Accessor& acc, uint32_t page, uint32_t l1, uint32_t valid_rows, Split& split) {
    using F = Faces<ELEM>;
    using SplitRef = Split&;
    if constexpr (MODE == EXPAND_ROWS) {  // row 0 of faces 0 and 1
        read_pieces<ELEM, Accessor, SplitRef>(acc, page, l1, F::row_bytes, 1, F::face_bytes, F::row_bytes, split);
    } else if constexpr (MODE == EXPAND_COLS) {  // col 0 lives in faces 0 and 2: their valid rows
        const uint32_t top = (valid_rows < FACE_DIM ? valid_rows : FACE_DIM) * F::row_bytes;
        const uint32_t bottom = valid_rows > FACE_DIM ? (valid_rows - FACE_DIM) * F::row_bytes : 0;
        read_pieces<ELEM, Accessor, SplitRef>(
            acc, page, l1, top, bottom != 0 ? 1 : 0, 2 * F::face_bytes, bottom, split);
    } else {  // element (0,0): face 0 row 0
        static_assert(MODE == EXPAND_BOTH, "aten_compare: unknown expansion mode");
        read_pieces<ELEM, Accessor, SplitRef>(acc, page, l1, F::row_bytes, 0, 0, 0, split);
    }
}

// Replicate a broadcast page's source bytes over the whole tile, in dependent rounds of same-offset local NoC copies
// (the caller tags them with a transaction id and waits once per round for all pages of the block). A RISC-V store
// loop over the tile was measured at ~1-2 us per page on Blackhole (row / col / outer cells 4.7-5.3 us without it vs
// 7.3-8.8 us with it), so the RISC-V only writes what the NoC cannot: the scalar's seed row, and a col page's rows
// (each row is its own element; a 2-byte shift is not a legal L1 -> L1 copy, offsets must match mod 16).
//   EXPAND_ROWS  round 0: row 0 -> rows 1-3 (faces 0, 1)   round 1: rows 0-3 -> rows 4-15   round 2: faces 0-1 -> 2-3
//   EXPAND_BOTH  round 0: seed row 0 of face 0 (RISC-V), row 0 -> rows 1-3   round 1: rows 0-3 -> rows 4-15 (face 0)
//                round 2: face 0 -> faces 1, 2, 3
//   EXPAND_COLS  round 0: faces 0 and 2, every row = its element 0 (RISC-V); face 0 -> face 1, face 2 -> face 3
// The RISC-V reads only L1 the NoC wrote after the caller's invalidate_l1_cache(); the fence after a RISC-V write
// orders its stores ahead of the copy commands that read them.
constexpr uint32_t EXPAND_ROUNDS = 3;

// L1_EXPAND false: the compute broadcasts the operand while loading it (bcast_in_compute), so the reader only reads
// the valid source bytes and expands nothing.
template <uint32_t MODE, bool L1_EXPAND = true>
constexpr uint32_t expand_rounds() {
    if constexpr (!L1_EXPAND) {
        return 0;
    }
    return MODE == EXPAND_COLS ? 1 : (MODE == EXPAND_NONE || MODE == EXPAND_ABSENT) ? 0 : EXPAND_ROUNDS;
}

// Rows [0, 4) of a face -> rows [4, 8), [8, 12), [12, 16) (round 1), after row 0 -> rows 1, 2, 3 (round 0).
template <uint32_t ELEM>
FORCE_INLINE void replicate_face_rows(uint32_t face, uint32_t round) {
    using F = Faces<ELEM>;
    const uint32_t chunk_rows = round == 0 ? 1 : 4;
    for (uint32_t k = 1; k < 4; ++k) {
        local_copy<ELEM>(face, face + k * chunk_rows * F::row_bytes, chunk_rows * F::row_bytes);
    }
}

template <uint32_t MODE, uint32_t ELEM>
__attribute__((noinline)) void expand_bcast_round(uint32_t l1, uint32_t round) {
#ifdef ATEN_COMPARE_ABLATE_EXPAND  // perf-ablation hook (off by default): no expansion stores / copies
    return;
#endif
    using F = Faces<ELEM>;
    constexpr uint32_t face_words = F::face_bytes / sizeof(uint32_t);
    volatile tt_l1_ptr uint32_t* tile = l1_words(l1);
    if constexpr (MODE == EXPAND_ROWS) {
        if (round < 2) {
            replicate_face_rows<ELEM>(l1, round);
            replicate_face_rows<ELEM>(l1 + F::face_bytes, round);
        } else {
            local_copy<ELEM>(l1, l1 + 2 * F::face_bytes, 2 * F::face_bytes);
        }
    } else if constexpr (MODE == EXPAND_BOTH) {
        if (round == 0) {
            const uint32_t v = element_word<ELEM>(l1);
            for (uint32_t i = 0; i < F::row_words; ++i) {
                tile[i] = v;
            }
            invalidate_l1_cache();
        }
        if (round < 2) {
            replicate_face_rows<ELEM>(l1, round);
        } else {
            for (uint32_t f = 1; f < 4; ++f) {
                local_copy<ELEM>(l1, l1 + f * F::face_bytes, F::face_bytes);
            }
        }
    } else {
        static_assert(MODE == EXPAND_COLS, "aten_compare: unknown expansion mode");
#ifndef ATEN_COMPARE_ABLATE_COLFILL  // perf-ablation hook (off by default): no RISC-V col fill
        for (uint32_t f = 0; f < 4; f += 2) {
            volatile tt_l1_ptr uint32_t* face = tile + f * face_words;
            for (uint32_t r = 0; r < FACE_DIM; ++r) {
                volatile tt_l1_ptr uint32_t* row = face + r * F::row_words;
                const uint32_t v = element_word<ELEM>(reinterpret_cast<uint32_t>(row));
                for (uint32_t i = 0; i < F::row_words; ++i) {
                    row[i] = v;
                }
            }
        }
        invalidate_l1_cache();
#endif
        local_copy<ELEM>(l1, l1 + F::face_bytes, F::face_bytes);
        local_copy<ELEM>(l1 + 2 * F::face_bytes, l1 + 3 * F::face_bytes, F::face_bytes);
    }
}

// One operand's side of load_operand_block / expand_bcast_block.
template <
    uint32_t cb_id,
    uint32_t MODE,
    uint32_t ELEM,
    uint32_t block_tiles,
    uint32_t cb_depth_blocks,
    uint32_t read_ahead_blocks,
    uint32_t resident_pages,
    bool l1_expand,
    bool split_stream,
    typename Accessor>
struct OperandReader {
    static constexpr bool present = MODE != EXPAND_ABSENT;
    static constexpr bool stream = MODE == EXPAND_NONE;
    static constexpr bool resident = present && !stream;
    static constexpr uint32_t page_bytes = Faces<ELEM>::tile_bytes;
    static constexpr uint32_t ring_pages = resident ? resident_pages : block_tiles * cb_depth_blocks;

    const Accessor& acc;  // a reference to the kernel's const accessor: keeps its page math compile-time folded
    uint32_t base;        // start of the CB region
    uint32_t end;         // one past its end
    // stream: the landing address of the next page of the block being issued
    uint32_t cursor = 0;
    // resident: the page of the current run, pages issued but not yet pushed, new pages per in-flight block
    uint32_t run_page = 0;
    bool has_run = false;
    uint32_t pending = 0;
    uint32_t new_pages[read_ahead_blocks] = {};

    explicit OperandReader(const Accessor& accessor) :
        acc(accessor),
        base(present ? get_write_ptr(cb_id) : 0),
        end(present ? get_write_ptr(cb_id) + ring_pages * page_bytes : 0) {}

    // The address `ahead` pages past the CB write pointer, wrapped.
    FORCE_INLINE uint32_t slot(uint32_t ahead) const {
        const uint32_t addr = get_write_ptr(cb_id) + ahead * page_bytes;
        return addr >= end ? addr - (end - base) : addr;
    }

    FORCE_INLINE void begin_block(uint32_t in_flight_blocks, uint32_t extent) {
        if constexpr (stream) {
            cb_reserve_back(cb_id, in_flight_blocks * block_tiles + extent);
            cursor = slot(in_flight_blocks * block_tiles);
        }
    }

    template <typename Split, typename ResSplit>
    FORCE_INLINE void issue_tile(
        uint32_t block_idx, uint32_t page, uint32_t valid_rows, Split& split, ResSplit& res_split) {
        if constexpr (stream) {
            if constexpr (split_stream) {
                using SplitRef = Split&;
                read_valid_rows<ELEM, Accessor, SplitRef>(acc, page, cursor, valid_rows, split);
            } else {
                read_valid_rows<ELEM>(acc, page, cursor, valid_rows);
            }
            cursor += page_bytes;
        } else if constexpr (!present) {
            return;
        } else if (!has_run || page != run_page) {  // a new run starts at this output tile
            cb_reserve_back(cb_id, pending + 1);
#if defined(ATEN_COMPARE_ABLATE_COL_READ) || defined(ATEN_COMPARE_ABLATE_ROW_READ)  // perf-ablation hooks (off)
            if constexpr (
#ifdef ATEN_COMPARE_ABLATE_COL_READ
                MODE != EXPAND_COLS &&
#endif
#ifdef ATEN_COMPARE_ABLATE_ROW_READ
                MODE != EXPAND_ROWS &&
#endif
                true)
#endif
                read_bcast_source<MODE, ELEM>(acc, page, slot(pending), valid_rows, res_split);
            ++pending;
            ++new_pages[block_idx % read_ahead_blocks];
            run_page = page;
            has_run = true;
        }
    }

    // gather_row0_block, one output tile: row 0 of a stream operand's page (faces 0 and 1) -> working-tile row j of the
    // page being issued; a resident operand starts a new run only at a working tile's first row.
    template <typename Split>
    FORCE_INLINE void gather_tile(uint32_t block_idx, uint32_t page, uint32_t j, uint32_t row_stride, Split& split) {
        if constexpr (stream) {
#ifndef ATEN_COMPARE_ABLATE_DM
            using F = Faces<ELEM>;
            constexpr uint8_t other_noc = 1 - noc_index;
            const uint64_t src = acc.get_noc_addr(page);
            const uint32_t dst = cursor + aten_compare::gather_row_offset(j, row_stride, F::row_bytes);
            for (uint32_t side = 0; side < 2; ++side) {  // faces 0 and 1 (2 and 3 in the working tile's lower half)
                const uint32_t offset = side * F::face_bytes;
                if (split.next_on_other()) {
                    noc_async_read<F::row_bytes>(
                        acc.get_noc_addr(page, offset, other_noc), dst + offset, F::row_bytes, other_noc);
                } else {
                    noc_async_read<F::row_bytes>(src + offset, dst + offset, F::row_bytes);
                }
            }
#endif
        } else if constexpr (resident) {
            if (j == 0) {
                NoSplit own_noc;  // a gathered scalar's one piece stays on this NoC
                issue_tile(block_idx, page, TILE_DIM, own_noc, own_noc);
            }
        }
    }

    // One expansion round over the retired block's new pages (every earlier page is pushed, so they are the first
    // ones past the write pointer); returns how many pages issued copies this round.
    FORCE_INLINE uint32_t expand_block_round(uint32_t block_idx, uint32_t round) {
        if constexpr (resident) {
            if (round < expand_rounds<MODE, l1_expand>()) {
                const uint32_t count = new_pages[block_idx % read_ahead_blocks];
                for (uint32_t j = 0; j < count; ++j) {
                    expand_bcast_round<MODE, ELEM>(slot(j), round);
                }
                return count;
            }
        }
        return 0;
    }

    FORCE_INLINE void push_block(uint32_t block_idx, uint32_t extent) {
        if constexpr (stream) {
            cb_push_back(cb_id, extent);
        } else if constexpr (resident) {
            // One page per push: cb_push_back wraps the write pointer only when it lands exactly on the CB's end,
            // and a page-granular ring of read_ahead_blocks * block_tiles + 1 pages has no block alignment.
            uint32_t& count = new_pages[block_idx % read_ahead_blocks];
            for (; count != 0; --count) {
                cb_push_back(cb_id, 1);
                --pending;
            }
        }
    }
};

}  // namespace

void kernel_main() {
    namespace ct = aten_compare::reader_ct;
    namespace rt = aten_compare::reader_rt;
    namespace common_slot = aten_compare::reader_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(ct::CB_DEPTH);
    constexpr uint32_t read_ahead_blocks = get_compile_time_arg_val(ct::READ_AHEAD);
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(ct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(ct::CB_B);
    constexpr uint32_t a_expand = get_compile_time_arg_val(ct::A_EXPAND);
    constexpr uint32_t b_expand = get_compile_time_arg_val(ct::B_EXPAND);
    constexpr uint32_t a_elem_bytes = get_compile_time_arg_val(ct::A_ELEM_BYTES);
    constexpr uint32_t b_elem_bytes = get_compile_time_arg_val(ct::B_ELEM_BYTES);
    constexpr uint32_t ht_level = get_compile_time_arg_val(ct::HT_LEVEL);  // walk level of the tile-row axis
    constexpr uint32_t a_resident_pages = get_compile_time_arg_val(ct::A_PAGES);
    constexpr uint32_t b_resident_pages = get_compile_time_arg_val(ct::B_PAGES);
    // walk_linear: every tensor's page id is the walk index (none / none, tile-aligned) — page ids are a counter and
    // no walk args are read. bottom_edge: the output's last tile-row is partial (valid-row reads there).
    constexpr bool walk_linear = get_compile_time_arg_val(ct::LINEAR) != 0;
    constexpr bool bottom_edge = get_compile_time_arg_val(ct::BOTTOM_EDGE) != 0;
    // row1_gather: output tiles per working tile (0: tile_stream), face-tile rows per working-tile row, and whether a
    // working tile ends at each output row's end (a resident operand's run can end there)
    constexpr uint32_t gather_tiles = get_compile_time_arg_val(ct::GATHER_TILES);
    constexpr uint32_t gather_row_stride = get_compile_time_arg_val(ct::GATHER_ROW_STRIDE);
    constexpr bool gather_breaks = get_compile_time_arg_val(ct::GATHER_BREAKS) != 0;
    constexpr bool gather = gather_tiles != 0;
    // split reads: num of every den row-0 pieces on the other NoC (0: none)
    constexpr uint32_t noc1_share_num = get_compile_time_arg_val(ct::NOC1_SHARE_NUM);
    constexpr uint32_t noc1_share_den = get_compile_time_arg_val(ct::NOC1_SHARE_DEN);
    // resident source pieces: num of every den on the other NoC, from a per-core phase (0: none)
    constexpr uint32_t res_share_num = get_compile_time_arg_val(ct::RES_SHARE_NUM);
    constexpr uint32_t res_share_den = get_compile_time_arg_val(ct::RES_SHARE_DEN);
    constexpr bool split_reads = noc1_share_num != 0 || res_share_num != 0;
    constexpr uint8_t other_noc = 1 - noc_index;
    static_assert(!split_reads || noc_mode == DM_DYNAMIC_NOC, "split reads: DM_DYNAMIC_NOC");
    // the other NoC's read ids count down from the top: one per block in flight
    auto other_trid = [](uint32_t k) { return NOC_MAX_TRANSACTION_ID - (k % read_ahead_blocks); };
    // per operand: a resident page is expanded here in L1 (1), or only its valid source bytes are read and the compute
    // broadcasts them while loading (0, bcast_in_compute)
    constexpr bool a_l1_expand = get_compile_time_arg_val(ct::A_L1_EXPAND) != 0;
    constexpr bool b_l1_expand = get_compile_time_arg_val(ct::B_L1_EXPAND) != 0;
    // split reads (noc1_share) apply to the stream pages (a burst tile_stream program: stream-only or
    // invariant-resident)
    constexpr bool split_stream = get_compile_time_arg_val(ct::SPLIT_STREAM) != 0;
    constexpr auto a_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    constexpr bool any_resident = expand_rounds<a_expand, a_l1_expand>() + expand_rounds<b_expand, b_l1_expand>() != 0;
    constexpr uint32_t expand_trid = read_ahead_blocks + 1;  // the expansion copies' transaction id
    static_assert(read_ahead_blocks >= 1 && read_ahead_blocks <= cb_depth_blocks, "read-ahead must fit the CB ring");
    static_assert(expand_trid <= NOC_MAX_TRANSACTION_ID, "read-ahead exceeds the NoC transaction id range");
    // tile_stream: at most 3 reads per stream page (bottom-edge valid rows), 2 per broadcast page, per output tile and
    // operand. row1_gather: 2 per output tile and stream operand, 1 per resident page (one block = one working tile).
    static_assert(
        (gather ? 4 * gather_tiles + 2 : 6 * block_tiles) <= NOC_MAX_TRANSACTION_ID_COUNT,
        "a block's reads exceed the per-id counter");
    static_assert(!gather || (block_tiles == 1 && !walk_linear), "row1_gather: one working page per block, walked");

    // ---- common runtime args: walk extents, a / b page-id deltas, valid rows of the last tile-row ----
    aten_compare::Walk walk;
    aten_compare::TileIndex a_page;
    aten_compare::TileIndex b_page;
    uint32_t last_row_valid_rows = TILE_DIM;
    uint32_t linear_stride = 1;  // walk_linear: page-id step between this core's tiles (cyclic split: the core count)
    if constexpr (!walk_linear) {
        auto common = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
        aten_compare::load_array(walk.ext, common, common_slot::EXT);
        aten_compare::load_array(a_page.delta, common, common_slot::A_DELTA);
        aten_compare::load_array(b_page.delta, common, common_slot::B_DELTA);
        last_row_valid_rows = get_common_arg_val<uint32_t>(common_slot::LAST_ROW_VALID_ROWS);
    } else {
        linear_stride = get_common_arg_val<uint32_t>(common_slot::LINEAR_STRIDE);
    }
    // the tensor addresses (common: the same on every core)
    const uint32_t a_addr = get_common_arg_val<uint32_t>(common_slot::A_ADDR);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(common_slot::B_ADDR);

    // ---- per-core runtime args: run length, first walk position and page ids ----
    const uint32_t core_tiles = get_arg_val<uint32_t>(rt::CORE_TILES);
    if constexpr (!walk_linear) {
        aten_compare::load_array(walk.ctr, [](uint32_t i) { return get_arg_val<uint32_t>(i); }, rt::CTR);
    }
    a_page.idx = get_arg_val<uint32_t>(rt::A_IDX);
    b_page.idx = get_arg_val<uint32_t>(rt::B_IDX);
    const uint32_t res_phase = get_arg_val<uint32_t>(rt::RES_PHASE);

    const auto a_acc = TensorAccessor(a_args, a_addr, Faces<a_elem_bytes>::tile_bytes);
    const auto b_acc = TensorAccessor(b_args, b_addr, Faces<b_elem_bytes>::tile_bytes);
    OperandReader<
        cb_a_tiles,
        a_expand,
        a_elem_bytes,
        block_tiles,
        cb_depth_blocks,
        read_ahead_blocks,
        a_resident_pages,
        a_l1_expand,
        split_stream,
        decltype(a_acc)>
        a_reader(a_acc);
    OperandReader<
        cb_b_tiles,
        b_expand,
        b_elem_bytes,
        block_tiles,
        cb_depth_blocks,
        read_ahead_blocks,
        b_resident_pages,
        b_l1_expand,
        split_stream,
        decltype(b_acc)>
        b_reader(b_acc);

    const Noc noc;  // this RISC-V's default NoC (the one noc_async_read issues on)
    const uint32_t last_ht = walk_linear ? 0 : walk.ext[ht_level] - 1;
    uint32_t tiles_left = core_tiles;
    // pages each in-flight block pushes per stream operand (tile_stream: its output tiles; row1_gather: 1 working page)
    uint32_t block_pages[read_ahead_blocks];
    PieceNocs<noc1_share_num, noc1_share_den> piece_nocs;
    PieceNocs<res_share_num, res_share_den> res_nocs;
    res_nocs.acc = res_phase;

    // Issue half of load_operand_block / gather_row0_block: block k's reads, tagged with its transaction id, into their
    // ring slots. Blocks are cut from the walk as it goes (tile_stream: block_tiles output tiles, the core's last block
    // ragged; row1_gather: one working tile), so the block count need not be known upfront.
    auto issue_operand_block = [&](uint32_t k) {
        const uint32_t in_flight = k < read_ahead_blocks ? k : read_ahead_blocks - 1;
        const uint32_t extent = gather ? 1 : (tiles_left < block_tiles ? tiles_left : block_tiles);
        block_pages[k % read_ahead_blocks] = extent;
        // Per-stage zones (permanent; perf_instrumentation.hpp): rd_reserve = back-pressure (compute has not freed
        // the stream ring), rd_issue = the block's read issue (RISC-bound on request count), rd_barrier = waiting
        // for the oldest block's reads to land, rd_expand = the L1 broadcast expansion.
        {
            MaybeDeviceZoneScope("rd_reserve");
            a_reader.begin_block(in_flight, extent);
            b_reader.begin_block(in_flight, extent);
        }
        MaybeDeviceZoneScope("rd_issue");
        dataflow_kernel_lib::set_read_trid(noc, (k % read_ahead_blocks) + 1);
        if constexpr (split_reads) {
            noc_async_read_set_trid(other_trid(k), other_noc);
        }
        if constexpr (gather) {
            aten_compare::walk_working_tile(
                walk,
                tiles_left,
                gather_tiles,
                gather_breaks,
                [&](uint32_t j) {
                    a_reader.gather_tile(k, a_page.idx, j, gather_row_stride, piece_nocs);
                    b_reader.gather_tile(k, b_page.idx, j, gather_row_stride, piece_nocs);
                },
                [&](uint32_t level) {
                    a_page.step(level);
                    b_page.step(level);
                });
            return;
        }
        for (uint32_t t = 0; t < extent; ++t) {
            const uint32_t valid_rows = bottom_edge && walk.ctr[ht_level] == last_ht ? last_row_valid_rows : TILE_DIM;
            a_reader.issue_tile(k, a_page.idx, valid_rows, piece_nocs, res_nocs);
            b_reader.issue_tile(k, b_page.idx, valid_rows, piece_nocs, res_nocs);
            if constexpr (walk_linear) {
                // a resident operand in a linear program is invariant (strides all 0): its page id never moves
                if constexpr (a_expand == EXPAND_NONE) {
                    a_page.idx += linear_stride;
                }
                if constexpr (b_expand == EXPAND_NONE) {
                    b_page.idx += linear_stride;
                }
            } else if (--tiles_left != 0) {
                const uint32_t level = walk.advance();
                a_page.step(level);
                b_page.step(level);
            }
        }
        if constexpr (walk_linear) {
            tiles_left -= extent;
        }
    };
    // Retire half: block k's id barrier, expand_bcast_block for the broadcast pages starting in it, then the pushes.
    auto retire_operand_block = [&](uint32_t k) {
        {
            MaybeDeviceZoneScope("rd_barrier");
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, (k % read_ahead_blocks) + 1);
            if constexpr (split_reads) {
                noc_async_read_barrier_with_trid(other_trid(k), other_noc);
            }
        }
        if constexpr (any_resident) {
            MaybeDeviceZoneScope("rd_expand");
            invalidate_l1_cache();  // the RISC-V reads source elements the NoC just wrote
            dataflow_kernel_lib::set_read_trid(noc, expand_trid);
            for (uint32_t round = 0; round < EXPAND_ROUNDS; ++round) {
                if (a_reader.expand_block_round(k, round) + b_reader.expand_block_round(k, round) == 0) {
                    break;  // rounds are a prefix per mode: nothing later either
                }
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, expand_trid);
            }
        }
        a_reader.push_block(k, block_pages[k % read_ahead_blocks]);
        b_reader.push_block(k, block_pages[k % read_ahead_blocks]);
    };

    uint32_t num_blocks = 0;
    while (tiles_left != 0) {
        if (num_blocks >= read_ahead_blocks) {
            retire_operand_block(num_blocks - read_ahead_blocks);  // same id as this block: frees it
        }
        issue_operand_block(num_blocks++);
    }
    const uint32_t first_undrained = num_blocks > read_ahead_blocks ? num_blocks - read_ahead_blocks : 0;
    for (uint32_t block_idx = first_undrained; block_idx < num_blocks; ++block_idx) {
        retire_operand_block(block_idx);
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads, as the firmware expects
    if constexpr (split_reads) {
        noc_async_read_set_trid(0, other_noc);
    }
}
