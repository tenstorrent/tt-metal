// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Reader (NCRISC / NoC0) of the one-tile-column regimes, W <= 16: load_left_faces_block.
//
// Faces 1 and 3 hold only padding and are never read. Each tile of a block lands in a 1024-B slot
// of the block's cb_left_faces page: the live-row prefix of face 0 at +0, of face 2 at +512.
// Block n's reads carry trid n % read_depth_max + 1. read_depth blocks are on the wire while this RISC
// builds its share of the oldest landed block's slot image (same_bank_slot_writes: rows
// [0, reader_rows) of g6_to_layout_slot_image.hpp, pushed on cb_slot_image). If the next block has
// still not landed after the build, more blocks are issued, up to read_depth_max: a core whose reads
// arrive late keeps more of them queued, a core whose reads keep up does not add to the queues.
// Only the oldest block's trid is waited on, so reads stay in flight across every wait.
// Zones (G6_STAGE_ZONES builds only): two run totals (TT_METAL_PROFILER_SUM), so a run of ~100 blocks
// stays inside the RISC's marker buffer: reader_load (reserve, read issue, trid wait) and
// reader_build (image reserve and this RISC's share of the build).

// r7_dual_noc_traffic: R7_READ_SPLIT = 1 issues the odd tiles of every block (both face reads of a
// tile on one NoC) on the other NoC, = 2 issues every other block on the other NoC, = 4 / 8 every fourth / eighth tile.
// Needs DM_DYNAMIC_NOC (each RISC owns its own command buffers on both NoCs; the writer, which also reads on its NoC,
// waits on its own trid). A block's trid is set and waited on both NoCs. R7_RAW_OTHER_NOC = 1 keeps DM_DEDICATED_NOC:
// the other NoC's reads go through that NoC's register-write command buffer (NCRISC_WR_REG_CMD_BUF = 2; the writer RISC
// that owns that NoC only uses buffers 0, 1 and, from firmware after the kernel, 3), programmed here as a read buffer
// with this core as the return address, and restored at the end. Its trid tag is set on that buffer only (the other
// NoC's read buffer 1 belongs to the writer). Raw LLK: bypasses noc_async_read / Noc::async_read, which
// in dedicated mode can only issue on read_cmd_buf, the other RISC's buffer on the other NoC.
#ifndef R7_READ_SPLIT
#define R7_READ_SPLIT 0
#endif
#ifndef R7_RAW_OTHER_NOC
#define R7_RAW_OTHER_NOC 0
#endif
constexpr uint32_t OTHER_BUF = 2;

FORCE_INLINE uint32_t local_coordinate(uint32_t noc) {
    const uint32_t id = NOC_CMD_BUF_READ_REG(noc, 0, NOC_CFG(NOC_ID_LOGICAL));
    const uint64_t xy = NOC_XY_ADDR(id & NOC_NODE_ID_MASK, (id >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK, 0);
    return (uint32_t)(xy >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
}

FORCE_INLINE void other_buf_setup(uint32_t noc) {
    NOC_CMD_BUF_WRITE_REG(
        noc,
        OTHER_BUF,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_RET_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_TARG_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_RET_ADDR_COORDINATE, local_coordinate(noc));
}

FORCE_INLINE void other_buf_restore(uint32_t noc) {
    while (!noc_cmd_buf_ready(noc, OTHER_BUF));
    ncrisc_noc_set_transaction_id(noc, OTHER_BUF, 0);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_TARG_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_TARG_ADDR_COORDINATE, local_coordinate(noc));
}

FORCE_INLINE void other_buf_read(uint32_t noc, uint64_t src, uint32_t dst, uint32_t len) {
    while (!noc_cmd_buf_ready(noc, OTHER_BUF));
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_TARG_ADDR_LO, (uint32_t)src);
    NOC_CMD_BUF_WRITE_REG(
        noc, OTHER_BUF, NOC_TARG_ADDR_COORDINATE, (uint32_t)(src >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_AT_LEN_BE, len);
    NOC_CMD_BUF_WRITE_REG(noc, OTHER_BUF, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

FORCE_INLINE void face_read(uint8_t noc, uint64_t src, uint32_t dst, uint32_t len) {
#if R7_RAW_OTHER_NOC
    if (noc != noc_index) {
        other_buf_read(noc, src, dst, len);
        return;
    }
#endif
    noc_async_read(src, dst, len, noc);
}

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_slot_image.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

using namespace g6_to_layout;
namespace dkl = dataflow_kernel_lib;

// Tiles are issued from tile `first` of the block on, wrapping; each lands in its own slot, so only
// the issue order depends on `first`.
template <typename Accessor>
FORCE_INLINE void load_left_faces(
    const Accessor& input, const Block& block, uint32_t slot0, uint32_t first, uint32_t block_noc_parity) {
    for (uint32_t n = 0, i = first; n < block.rows; ++n, i = i + 1 == block.rows ? 0 : i + 1) {
        const uint32_t g = block.tile_row + i;
        const uint32_t slot = slot0 + i * LEFT_SLOT_BYTES;
        const uint32_t live_rows = live_rows_of(g);
        const uint32_t top_rows = min_u32(live_rows, FACE_HW);
#if R7_READ_SPLIT == 1
        const uint8_t noc = (i & 1) ? 1 - noc_index : noc_index;
#elif R7_READ_SPLIT == 2
        const uint8_t noc = block_noc_parity ? 1 - noc_index : noc_index;
#elif R7_READ_SPLIT == 4
        const uint8_t noc = (i & 3) == 3 ? 1 - noc_index : noc_index;
#elif R7_READ_SPLIT == 8
        const uint8_t noc = (i & 7) == 7 ? 1 - noc_index : noc_index;
#else
        const uint8_t noc = noc_index;
#endif
        const uint64_t src = input.get_noc_addr(g, 0, noc);
        face_read(noc, src, slot, top_rows * FACE_ROW_BYTES);
        if (live_rows > FACE_HW) {
            face_read(noc, src + 2 * FACE_BYTES, slot + FACE_BYTES, (live_rows - FACE_HW) * FACE_ROW_BYTES);
        }
    }
}

// Non-blocking twin of async_read_barrier_with_trid: true once every read tagged `trid` has landed.
// The command-buffer poll orders the counter read after the NIU has taken the last issued read.
FORCE_INLINE bool reads_landed(Noc noc, uint32_t trid) {
    const uint32_t noc_id = noc.get_noc_id();
    while (!noc_cmd_buf_ready(noc_id, read_cmd_buf));
    bool landed = ncrisc_noc_read_with_transaction_id_flushed(noc_id, trid);
#if R7_READ_SPLIT
    while (!noc_cmd_buf_ready(1 - noc_id, R7_RAW_OTHER_NOC ? OTHER_BUF : read_cmd_buf));
    landed = landed && ncrisc_noc_read_with_transaction_id_flushed(1 - noc_id, trid);
#endif
    return landed;
}

FORCE_INLINE void set_trid_both(Noc noc, uint32_t trid) {
    dkl::set_read_trid(noc, trid);
#if R7_READ_SPLIT && R7_RAW_OTHER_NOC
    while (!noc_cmd_buf_ready(1 - noc.get_noc_id(), OTHER_BUF));
    ncrisc_noc_set_transaction_id(1 - noc.get_noc_id(), OTHER_BUF, trid);
#elif R7_READ_SPLIT
    dkl::set_read_trid(Noc(1 - noc.get_noc_id()), trid);
#endif
}

FORCE_INLINE void barrier_trid_both(Noc noc, uint32_t trid) {
    dkl::async_read_barrier_with_trid(noc, trid);
#if R7_READ_SPLIT && R7_RAW_OTHER_NOC
    while (!noc_cmd_buf_ready(1 - noc.get_noc_id(), OTHER_BUF));
    while (!ncrisc_noc_read_with_transaction_id_flushed(1 - noc.get_noc_id(), trid));
#elif R7_READ_SPLIT
    dkl::async_read_barrier_with_trid(Noc(1 - noc.get_noc_id()), trid);
#endif
}

void kernel_main() {
    constexpr uint32_t cb_left_faces = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool slot_writes = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr uint32_t cb_slot_image = get_compile_time_arg_val(Geometry::next_ct_arg + 2);
    constexpr uint32_t reader_slot_eighths = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    constexpr uint32_t read_depth = get_compile_time_arg_val(Geometry::next_ct_arg + 5);
    constexpr uint32_t read_depth_max = get_compile_time_arg_val(Geometry::next_ct_arg + 6);
    constexpr uint32_t faces_depth = get_compile_time_arg_val(Geometry::next_ct_arg + 7);
    constexpr bool read_stagger = get_compile_time_arg_val(Geometry::next_ct_arg + 8) != 0;
    constexpr auto input_args = TensorAccessorArgs<Geometry::next_ct_arg + 9>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr uint32_t faces_page_bytes = Geometry::block_rows_tiles * LEFT_SLOT_BYTES;
    static_assert(Geometry::tensor_cols_tiles == 1 && Geometry::width <= FACE_HW);
    // Issuing a block reserves up to read_depth_max pages while the page of the block being built is
    // still held: the writer pops it only after this RISC's share of its image, built after the issue.
    static_assert(read_depth >= 1 && read_depth <= read_depth_max && read_depth_max <= NOC_MAX_TRANSACTION_ID);
    static_assert(read_depth_max + 1 <= faces_depth);
    static_assert(2 * Geometry::block_rows_tiles <= NOC_MAX_TRANSACTION_ID_COUNT);

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    const auto input = TensorAccessor(input_args, input_addr);
    // Only the output's bank interleaving is needed here (the run layout), never its address.
    const uint32_t banks = TensorAccessor(output_args, 0).contiguous_page_stride();
    // bank_stagger: each block's first read goes to bank (x + y) % in_banks of this core's logical
    // coordinates, so neighbouring cores open their blocks on different banks.
    const uint32_t in_banks = input.contiguous_page_stride();
    const uint32_t stagger_bank = (get_absolute_logical_x() + get_absolute_logical_y()) % in_banks;
    auto first_tile = [&](const Block& block) -> uint32_t {
        if constexpr (!read_stagger) {
            return 0;
        }
        return (stagger_bank + in_banks - block.tile_row % in_banks) % in_banks % block.rows;
    };

    G6_ZONE("g6_face_reader");
    Noc noc;
#if R7_READ_SPLIT && R7_RAW_OTHER_NOC
    other_buf_setup(1 - noc_index);
#endif
    // Block n lands in page n % faces_depth: the CB write pointer only advances on a push, so it
    // lags the blocks issued ahead of it, and their pages are addressed from the ring base.
    const uint32_t faces_base = get_write_ptr(cb_left_faces);
    BlockWalk walk{tile_begin, tile_begin + num_tiles};
    Block in_flight[read_depth_max];
    uint32_t issued = 0;
    uint32_t pushed = 0;

    // Issues the next block's reads while fewer than `depth` blocks are in flight.
    auto issue_below = [&](uint32_t depth) {
        Block next;
        if (issued - pushed >= depth || !walk.next(next)) {
            return false;
        }
        cb_reserve_back(cb_left_faces, issued - pushed + 1);
        set_trid_both(noc, issued % read_depth_max + 1);
        load_left_faces(
            input, next, faces_base + issued % faces_depth * faces_page_bytes, first_tile(next), issued & 1);
        in_flight[issued % read_depth_max] = next;
        ++issued;
        return true;
    };
    auto land_oldest = [&]() {
        const uint32_t trid = pushed % read_depth_max + 1;
        if constexpr (read_depth_max > read_depth) {
            while (!reads_landed(noc, trid) && issue_below(read_depth_max)) {
            }
        }
        barrier_trid_both(noc, trid);
        cb_push_back(cb_left_faces, 1);
        ++pushed;
    };

    {
        G6_ZONE_SUM1("reader_load");
        while (issue_below(read_depth)) {
        }
        if (issued > 0) {
            land_oldest();
        }
    }
    while (pushed > 0) {
        const uint32_t k = pushed - 1;
        const Block block = in_flight[k % read_depth_max];
        const uint32_t faces = faces_base + k % faces_depth * faces_page_bytes;
        {
            G6_ZONE_SUM1("reader_load");
            while (issue_below(read_depth)) {
            }
        }
        if constexpr (slot_writes) {
            G6_ZONE_SUM2("reader_build");
            const SlotRuns<slot_bytes> runs(block, banks);
            cb_reserve_back(cb_slot_image, 1);
            // RISC copies: this RISC's NoC reads of the next blocks are in flight.
            build_slot_rows<slot_bytes, false>(
                block, runs, faces, get_write_ptr(cb_slot_image), 0, runs.reader_rows(reader_slot_eighths));
            cb_push_back(cb_slot_image, 1);
        }
        if (pushed == issued) {
            break;
        }
        {
            G6_ZONE_SUM1("reader_load");
            land_oldest();
        }
    }
    set_trid_both(noc, 0);
#if R7_READ_SPLIT && R7_RAW_OTHER_NOC
    other_buf_restore(1 - noc_index);
#endif
}
