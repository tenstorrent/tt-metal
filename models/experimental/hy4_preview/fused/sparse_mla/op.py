# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptors of the sparse-MLA piece, launched with ``ttnn.generic_op`` on one chip.

    read_rows   the row readers and converters alone: selected packed rows -> BF16 K tiles in a tensor
    attend      rows by id from DRAM -> partial (O, max, sum) per user and head (layout.py states the contract)
    append      one new packed row per user at a given position

Cores (layout.sblocks): 8 S-blocks of 2 reader / converter cores and 8 attention cores (8 heads each). Chunk c
(128 list entries) of user u is served by S-block (u + c) % 8, so 8 users with at most 128 rows each run side by
side; a user's S-blocks merge their partials along a tree and the user's partial ends on S-block u.

Interfaces to the other pieces of the decode layer
---------------------------------------------------
kv    (from prefill, and from ``append``) the prefill stack's packed KV storage of this chip,
      [slots, 1, R, 656] fp8_e4m3 ROW_MAJOR, ND-sharded [1, 1, 32, 656] round-robin over the DRAM banks;
      slot = user * num_layers + layer, ``layer`` is a common runtime argument of the readers.
sel   (from the selection: pieces 4 and 6) uint32 [1, 1, 1 + users, topk] ROW_MAJOR, any buffer a TensorAccessor
      reads: row 0 = how many of each user's picks this chip holds, row 1 + u = their rows in this chip's slab
      of the user's slot (row(p) = (p // 4096) * 128 + p % 128), valid entries first, any order, no holes. It
      must be complete when the program starts: four kernels read the count row, each at its own start. Each
      clamps a count to topk at the read (kernels/sm_dm.hpp COUNT_CAP), so a count row holding anything gives
      the same chunks on every core.
q     (from the query all-to-all: piece 7) page (u, g) = the absorbed queries of heads 8g .. 8g + 7 of user u:
      reference/attention_decode.py ``latent_queries`` (q_nope W_k | q_rope), [8, 576] BF16 as 18 tiles of
      [8, 32], in the cache's frame (tt/frames.py tail_to_device) and NOT scaled (the softmax scale 1/16 is
      applied in the exponent). Read once by attention core (b, g) for every user S-block b has a chunk of.
out   (to the cross-chip merge: piece 6) page (u, g) = the partial of user u, heads 8g .. 8g + 7: O as 16 tiles
      of [8, 32] BF16 (unnormalised, latent space), then one [8, 32] tile with max in column 0 and sum in column
      1 (max of the UNSCALED logits), then a status page. Written by attention core (u, g), which also holds it
      in its cb_final_o / cb_final_ms until it is written: a fused merge can take it from there. The sink is not
      in it. A user without rows on the chip gets O = 0, sum = 0, max = layout.EMPTY_MAX.
append: ``rows`` are packed rows (656 bytes) as the prefill stack packs them (per_token_cast_to_fp8 with
      power-of-two scales, pack_scaled_fp8_kv_cache); ``positions`` come from a device tensor.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import torch

import ttnn
import ttnn._ttnn.program_descriptor as _pd
from models.experimental.hy4_preview.fused.sparse_mla.layout import (
    EMPTY_MAX_BF16,
    TILE,
    X0_LEFT,
    X0_RIGHT,
    SparseMlaConfig,
    pack_tiny,
    sblocks,
    unpack_tiny,
)

KERNEL_DIR = "models/experimental/hy4_preview/fused/sparse_mla/kernels/"
assert (Path(__file__).parent / "kernels").is_dir()

# CB ids of a reader core. R_K is the attention cores' K buffer: declared on the readers too so that it has one L1
# address everywhere; a reader sends its converted slabs (R_KOUT) into it.
R_ROWS, R_K, R_SCALE, R_LAT, R_ROPE_RM, R_CTRL, R_IDX, R_HDR, R_KOUT = range(9)
R_FRAMES = 9  # the frame tables of fused/kv_store (an L1 tensor) under the row reader, with ``frames``
FRAMES_DEFAULT = os.environ.get("HY4_SM_FRAMES") == "1"  # tests: every SparseMla reads rows through frame tables
KV_STORE_KERNELS = str(Path(__file__).parent.parent / "kv_store" / "kernels")
# CB ids of an attention core (A_Q must be 0: the compute kernel's hardware startup is seeded from CB 0).
(A_Q, A_K, A_MASK, A_MS_IN, A_OUT_IN, A_SEND_O, A_SEND_MS, A_FINAL_O, A_FINAL_MS) = range(9)
(A_PART_O, A_PART_MS, A_TMP_O, A_TMP_MS, A_CTRL, A_HDR_IO, A_HDR_K) = range(9, 16)
A_EMPTY = 16  # SM_ROWS: the empty partial of a user without rows (the io kernel's own buffer)
A_FINAL2_MS, A_FINAL2_O = 17, 18  # SM_LAYER_ROWS: the final partial of user b + groups (LayerIo with 16 token rows)
RECEIVE_SLOTS = 7  # SM_ROWS: merge partials that can be due on one S-block for 8 users (relative indices 0..7)
assert A_K == R_K
SEM_READY, SEM_DATA, SEM_MERGE, SEM_ERR = 0, 1, 2, 5  # SEM_MERGE .. SEM_MERGE + 2: one per merge step
NUM_SEMAPHORES = 6
TINY_ROWS = 8
# Columns of the [8, 32] max/sum tile the flash-attention LLKs pack (row = head).
MS_MAX_COL, MS_SUM_COL = 0, 1
# The count scratch (R_HDR, A_HDR_IO, A_HDR_K) in the source form: four pieces at 0, 32, 64, 128 (kernels/sm_dm.hpp
# read_source, SOURCE_SCRATCH_BYTES 160), in 64-byte units
HDR_SOURCE = 192
STATUS_MAGIC = float(struct.unpack("<f", struct.pack("<I", 0x4D4B << 16))[0])  # the bf16 0x4D4B a root core writes


def core_set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _dm(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def _cb(cores, index, dtype, page, pages, extra=()):
    formats = [ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)]
    formats += [ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=page) for i, d in extra]
    return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores, format_descriptors=formats)


def _tiny_cb(cores, index, pages):
    """A CB of [8, 32] BF16 tiles (512 bytes): the tile shape of the 8-head flash-attention LLKs."""
    tile = ttnn.Tile((TINY_ROWS, TILE))
    page = tile.get_tile_size(ttnn.bfloat16)
    fmt = ttnn.CBFormatDescriptor(
        buffer_index=index, data_format=ttnn.bfloat16, page_size=page, tile=ttnn.TileDescriptor(tile)
    )
    return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores, format_descriptors=[fmt])


class LayerIo:
    """attend_program as a part of a layer program (fused/layer_attn): where the queries come from and where the
    partials go, instead of the q and out tensors.

    arena, final_offset   an L1 tensor over the attention cores and the offset in it at which every attention core
                          packs its final partial: [max / sum tile | 16 O tiles], 8,704 B (cb_final_ms and
                          cb_final_o are laid over it)
    q_go                  L1 address of the word (on every attention core) that says the group's queries are on its
                          landing core; the core takes 1 off it
    q_landing             L1 address, on the landing core of a head group, of that group's absorbed queries as the
                          query units pack them: [head 8 g .. 8 g + 7][18 tiles of [8 users, 32]]
    merge_cores           8 logical cores: core g is the landing core of head group g, core u the merge core of user u
    local_word            L1 address of the word on merge core u counted when (u, own group) is packed
    sender_core, group_words   the chip's sender core and the L1 address there of 8 words, one per head group,
                          counted when a partial of another group is packed
    own_group             the head group this chip keeps (its mesh row)
    keep_out              also write the partial to the out tensor (tests)
    mask                  L1 address (the same on every core) of the pass's row mask, a host-written word with bit r
                          set when token row r is live, or None (every row is live)

    With 2 x groups users (16 token rows queued on the 8 S-blocks; kernels built with SM_LAYER_ROWS): an attention
    core packs TWO final partials, the one of user b at final_offset and the one of user b + groups 8,704 B behind
    it, and counts each in its own byte of the word (byte 0: user b, byte 1: user b + groups); the landing holds
    [16 users, 32] tiles; a row that is not live leaves no partial and no count."""

    def __init__(
        self,
        arena,
        final_offset,
        q_go,
        q_landing,
        merge_cores,
        local_word,
        sender_core,
        group_words,
        own_group,
        keep_out=False,
        mask=None,
        stamps=None,
        relay=None,
        sender2=None,
        early=False,
        x4q=None,
        push=None,
        over=None,
    ):
        # over: dict(k=offset, small=(offset, bytes)) of arena ranges that no core of the S-blocks uses in the
        # program, or None. The K buffer (two chunks of K tiles on every reader and attention core) is then laid over
        # the arena at ``k`` and, as far as ``small`` holds them, the attention cores' query pages and partial
        # buffers (A_Q, A_SEND_O, A_PART_O) over that range, instead of taking the program's own circular-buffer
        # space: the arena is one L1 tensor over the grid and an S-block core uses little of it, while these cores'
        # buffers are the largest sets of the layer (what a 16-row step at serving does not have room for)
        self.over = None if over is None else dict(over)
        # push: the L1 address (the same on every attention core) of a persistent word, or None. With it a partial
        # of another head group is written into the sender core's staging slot by the attention core itself, when
        # that word (the grant) holds the slot's address (kernels/sm_attn_io.cpp SM_LAYER_PUSH)
        self.push = None if push is None else int(push)
        # x4q: (the chip's mesh column, the four piece addresses on a group's core [own, east, opposite, west]) or
        # None. With it an attention core does not leave its partial to be pulled whole: it writes it as four pair
        # pieces to its group's core and counts there and on the sender core (kernels/sm_attn_io.cpp SM_LAYER_X4Q)
        self.x4q = None if x4q is None else (int(x4q[0]), [int(a) for a in x4q[1]])
        # early: the go word carries one bit per source chip of the head group, and an attention core reads a
        # chip's pieces of its query pages when that chip's bit appears (kernels/sm_attn_io.cpp SM_LAYER_EARLY)
        self.early = bool(early)
        # stamps (measurement): L1 address, the same on every attention core, of 4 persistent words for the io
        # kernel's wall-clock stamps (kernels/sm_attn_io.cpp SM_STAMP); None: none, the kernel's text as it is
        self.stamps = None if stamps is None else int(stamps)
        # relay: the L1 address (the same on every reader core) of persistent memory for the K relay of a two-converter
        # S-block (kernels/sm_mcast.cpp SM_K_RELAY: K_RELAY_BYTES of it), or None
        self.relay = None if relay is None else int(relay)
        # sender2: (core, mask of head groups) of the chip's second sender core (the fabric's second link), or None:
        # an attention core counts the final partial of a group of the mask there (kernels/sm_attn_io.cpp SM_LAYER_S2)
        self.sender2 = None if sender2 is None else (tuple(sender2[0]), int(sender2[1]))
        self.mask = None if mask is None else int(mask)
        self.arena, self.final_offset = arena, int(final_offset)
        self.q_go, self.q_landing, self.local_word, self.group_words = (
            int(q_go),
            int(q_landing),
            int(local_word),
            int(group_words),
        )
        self.merge_cores, self.sender_core = [tuple(c) for c in merge_cores], tuple(sender_core)
        self.own_group, self.keep_out = int(own_group), keep_out


def source_drops_tensor(mesh):
    """A drop counter's page (SparseMla.source_drops): [1, 1, 1, 16] uint32 zeros in DRAM on every chip."""
    t = ttnn.from_torch(
        torch.zeros(1, 1, 1, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.synchronize_device(mesh)
    return t


class SparseMla:
    def __init__(self, cfg: SparseMlaConfig, device, k_first: bool = False, frames=None, split_noc=None):
        """k_first: declare the K buffer before the readers' own buffers. It is one buffer over readers and
        attention cores, and a buffer over several core ranges starts above everything declared before it on any of
        them: declared after the readers' 406,720 B it leaves a hole of that size on every attention core
        (1,145,216 B of circular buffers there against 738,496 B). False: the order the piece was measured with."""
        self.cfg = cfg
        self.device = device
        self.k_first = k_first
        # split_noc: the attention cores' two data-movement kernels swap their NoCs on the S-blocks of the right
        # half (io kernel NOC_0, K receiver NOC_1; the left half as it was: io NOC_1, K receiver NOC_0). In the
        # layer form every attention core of a head group reads its query pieces from ONE landing core (2,304
        # requests of 32 B a group, which that core's NoC interface serves at about 9 ns each): with the swap the
        # landing core's two interfaces serve half each. Both kernels only issue unicast transactions.
        # None: the environment's HY4_SM_SPLIT_NOC ("1": on), else off.
        self.split_noc = os.environ.get("HY4_SM_SPLIT_NOC") == "1" if split_noc is None else bool(split_noc)
        # k_relay (HY4_SM_K_RELAY=1; two converters an S-block, 8 token rows): kernels/sm_mcast.cpp SM_K_RELAY
        self.k_relay = os.environ.get("HY4_SM_K_RELAY") == "1" and cfg.converters == 2 and cfg.users <= cfg.groups
        self.k_relay_bytes = cfg.slabs * cfg.dht * 2048  # two chunks' odd slabs: (slabs / 2) x 2 slabs of K tiles
        self.relay_own = None
        # conv_batch: tiles a DEST section of the converter's scale multiply (0: one, the kernel's text as it was;
        # HY4_SM_CONV_BATCH=1 in the environment: 4)
        self.conv_batch = 4 if os.environ.get("HY4_SM_CONV_BATCH") == "1" else 0
        self.blocks = sblocks(cfg)
        # reader_stamps (measurement, HY4_SM_READER_STAMPS=1): 16 words on every reader core for the reader's and the
        # K sender's per-slab stamps (kernels/sm_reader.cpp, sm_mcast.cpp SM_RSTAMP); read_reader_stamps()
        self.reader_stamps = None
        if os.environ.get("HY4_SM_READER_STAMPS") == "1":
            from models.experimental.hy4_preview.fused.layer_common import transport as _tp

            self.reader_stamps = _tp.core_buffer(
                device, [c for blk in self.blocks for c in blk.readers], 64, ttnn.uint32, width=16
            )
            ttnn.synchronize_device(device)
        # fwd_counts (HY4_SM_FWD_COUNTS=1; 8 token rows): the attention cores' kernels take the counts from the block's
        # first K sender instead of reading the count row from DRAM themselves (kernels/sm_dm.hpp read_counts
        # SM_FWD_COUNTS): a persistent page of 16 words on every reader and attention core
        self.fwd_counts = None
        if os.environ.get("HY4_SM_FWD_COUNTS") == "1" and cfg.users <= cfg.groups:
            from models.experimental.hy4_preview.fused.layer_common import transport as _tp

            self.count_page = _tp.core_buffer(
                device, [c for blk in self.blocks for c in blk.readers + blk.attention], 64, ttnn.uint32, width=16
            )
            ttnn.synchronize_device(device)
            self.fwd_counts = _tp.address(self.count_page)
        grid = device.compute_with_storage_grid_size()
        noc = lambda c: device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        self.coords = []  # per S-block: reader 0 and attention group 0, NoC coordinates (kernels/sm_common.hpp)
        for blk in self.blocks:
            for x, y in (*blk.readers, *blk.attention):
                assert x < grid.x and y < grid.y, f"core ({x}, {y}) is outside the {grid.x}x{grid.y} worker grid"
            r0, a0 = noc(blk.readers[0]), noc(blk.attention[0])
            for v, core in enumerate(blk.readers):
                assert (noc(core).x, noc(core).y) == (r0.x, r0.y + v), "reader cores are not stacked in NoC space"
            for g, core in enumerate(blk.attention):
                assert (noc(core).x, noc(core).y) == (a0.x + g % 4, a0.y + g // 4), "attention cores: not 4x2"
            self.coords += [r0.x, r0.y, a0.x, a0.y]
        # both reader columns whole, also the cores that hold no reader: rectangles launch faster than single cores
        self.readers = core_set([(x0, y) for x0 in (X0_LEFT, X0_RIGHT) for y in range(cfg.groups)])
        self.attention = core_set([c for blk in self.blocks for c in blk.attention])
        half = len(self.blocks) // 2
        self.att_half = [
            core_set([c for blk in self.blocks[:half] for c in blk.attention]),
            core_set([c for blk in self.blocks[half:] for c in blk.attention]),
        ]
        self.both = core_set(
            [(x0, y) for x0 in (X0_LEFT, X0_RIGHT) for y in range(cfg.groups)]
            + [c for blk in self.blocks for c in blk.attention]
        )
        self.banks = device.dram_grid_size().x
        assert self.banks & (self.banks - 1) == 0
        # Global semaphores (persistent L1 words on every core of the piece), not program semaphores: the
        # dispatcher initialises a program semaphore on every core at every launch, about 4 us each on these
        # cores (tests/test_latency.py test_launch_shapes). The kernels leave them at zero.
        self.semaphores = [ttnn.create_global_semaphore(device, self.both, 0) for _ in range(NUM_SEMAPHORES)]
        self.sem = [ttnn.get_global_semaphore_address(s) for s in self.semaphores]
        # frames: the row reader takes a row's address from fused/kv_store's frame table of its user instead of the
        # slot arithmetic (kernels/sm_reader.cpp SM_FRAMES). True: today's slot-major store (identity tables: the
        # same bytes); a kv_store Geometry: that layout (a frame-major pool), tables from set_frames.
        self.device, self.mcast_defines, self.timing = device, [], None
        # source_drops: the drop counter of the SOURCE form (kernels/sm_reader.cpp SM_SOURCE_DROPS), one DRAM page of
        # 16 uint32 a chip (word 0 the count; spec hy4_specs/dfly2_device_spec.md 3.5, R1 and R6: it survives a prefill
        # pass and takes no L1). A model with a draft section hands it the page it made while it was built
        # (source_drops_tensor(), fused/dfly2 section.py Drafter.build: inside the serving form's decode range and
        # before its captures); else source_drops_page() makes it with the first program in that form;
        # read_source_drops(), write_source_drops()
        self.source_drops = None
        # More token rows than S-blocks (16 on 8; layer_attn PLAN.md section 19): rows u and u + groups queue on the
        # same S-blocks, a user's partial ends on S-block u % groups, and only the (user, step) pairs in which a merge
        # partial is due get a receive slot. The kernels' other form (SM_ROWS); with users == groups nothing changes.
        self.rows = cfg.users > cfg.groups
        self.rows_defines = [("SM_ROWS", "1")] if self.rows else []
        self.geometry = self.frame_tables = None
        if frames is None:
            frames = FRAMES_DEFAULT
        if frames:
            from models.experimental.hy4_preview.fused.kv_store import device as kv_device
            from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames

            if frames is True:
                assert cfg.rows_per_slot % kv_frames.FRAME_ROWS == 0, "a frame is 256 stripe rows"
                kind = kv_frames.Kind(
                    "latent", cfg.num_layers, cfg.row_bytes, cfg.shard_rows * cfg.row_stride, cfg.row_stride
                )
                frames = kv_frames.Geometry.contiguous(kind, cfg.rows_per_slot // kv_frames.FRAME_ROWS)
            self.geometry = frames
            reader_cores = [(x0, y) for x0 in (X0_LEFT, X0_RIGHT) for y in range(cfg.groups)]
            self.frame_tables = kv_device.FrameTables(device, reader_cores, rows=cfg.users)
            if frames.frame_stride == 1:
                self.set_frames([frames.identity_table(u) for u in range(cfg.users)])

    def mcast_timing(self):
        """Measurement only: build the K sender with stamps around its multicasts (kernels/sm_mcast.cpp
        SM_MCAST_TIMING) from now on; read_mcast_timing() returns them."""
        from models.experimental.hy4_preview.fused.layer_common import transport as tp

        self.reader_cores = [(x0, y) for x0 in (X0_LEFT, X0_RIGHT) for y in range(self.cfg.groups)]
        self.timing = tp.core_buffer(self.device, self.reader_cores, 64, ttnn.uint32, width=16)
        ttnn.synchronize_device(self.device)
        self.mcast_defines = [("SM_MCAST_TIMING", f"{tp.address(self.timing)}u")]

    def _rstamp(self):
        if self.reader_stamps is None:
            return []
        from models.experimental.hy4_preview.fused.layer_common import transport as _tp

        return [("SM_RSTAMP", f"{_tp.address(self.reader_stamps)}u")]

    def read_reader_stamps(self, device_index: int = 0) -> torch.Tensor:
        """[reader cores, 16] int64: the reader's and the K sender's per-slab stamps of the last launch."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.reader_stamps)[device_index]).to(torch.int64) & 0xFFFFFFFF
        return t.reshape(-1, 16)

    def read_mcast_timing(self, device_index: int = 0) -> torch.Tensor:
        """[reader cores (left column rows 0..7, then right), 16] int64: the K sender's words of the last launch."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.timing)[device_index]).to(torch.int64) & 0xFFFFFFFF
        return t.reshape(len(self.reader_cores), 16)

    def set_frames(self, tables):
        """tables: 8 x 128 frame bases, one table per user (kv_store's KvStore.table). In place."""
        self.frame_tables.write([v for t in tables for v in t])

    def _frames_tensor(self, chip=None):
        t = self.frame_tables.tensor
        return t if chip is None else ttnn.get_device_tensors(t)[chip]

    def reset_semaphores(self):
        """After a launch that did not end cleanly (a wait expired): counters may be left non-zero."""
        for s in self.semaphores:
            ttnn.reset_global_semaphore_value(s, 0)

    # ---- shared pieces -------------------------------------------------------------------------------------
    def check_kv(self, kv):
        cfg = self.cfg
        assert kv.dtype == ttnn.fp8_e4m3 and kv.layout == ttnn.ROW_MAJOR_LAYOUT, (kv.dtype, kv.layout)
        assert tuple(kv.shape)[1:] == (1, cfg.rows_per_slot, cfg.row_bytes), tuple(kv.shape)
        spec = kv.memory_config().nd_shard_spec
        assert spec is not None and list(spec.shard_shape) == [1, 1, cfg.shard_rows, cfg.row_bytes], spec
        assert cfg.rows_per_slot % cfg.shard_rows == 0

    @property
    def idx_scratch_bytes(self) -> int:
        """The reader's scratch page: ids of the current chunk | ids of an early-fetched chunk | header."""
        return 2 * self.cfg.chunk_rows * 4 + 64

    def _reader_named(self):
        cfg = self.cfg
        return [
            ("rows_slabs", 2),  # slabs R_ROWS and R_SCALE hold (kernels/sm_reader.cpp SM_READ_AHEAD)
            ("cb_rows", R_ROWS),
            ("cb_k", R_K),
            ("cb_kout", R_KOUT),
            ("cb_scale", R_SCALE),
            ("cb_lat", R_LAT),
            ("cb_rope_rm", R_ROPE_RM),
            ("cb_ctrl", R_CTRL),
            ("cb_idx", R_IDX),
            ("cb_hdr", R_HDR),
            ("users", cfg.users),
            ("groups", cfg.groups),
            ("converters", cfg.converters),
            ("head_groups", cfg.head_groups),
            ("chunk_rows", cfg.chunk_rows),
            ("topk", cfg.topk),
            ("row_stride", cfg.row_stride),
            ("latent", cfg.latent),
            ("rope", cfg.rope),
            ("dht", cfg.dht),
            ("scale_blocks", cfg.scale_blocks),
            ("rows_per_slot", cfg.rows_per_slot),
            ("slot_stride", cfg.num_layers),
            ("banks", self.banks),
            ("shard_rows", cfg.shard_rows),
            ("x0_left", X0_LEFT),
            ("x0_right", X0_RIGHT),
            ("sem_ready", self.sem[SEM_READY]),
            ("sem_data", self.sem[SEM_DATA]),
            ("sem_err", self.sem[SEM_ERR]),
            ("tbl_mcast", 1),  # index of the coordinate table in the sender's common runtime arguments
        ] + (
            [("cb_frames", R_FRAMES), ("slot_bytes", self.geometry.slot_bytes(1))] if self.geometry is not None else []
        )

    def _reader_cbs(self, readers, chip=None, hdr=64):
        """hdr: the bytes of the reader cores' count scratch (R_HDR); 64, or HDR_SOURCE in the source form."""
        cfg = self.cfg
        bf16, fp32 = ttnn.bfloat16, ttnn.float32
        own = -(-cfg.slabs // cfg.converters)  # slabs of a chunk one converter makes
        return [
            # two 32-row slabs of packed rows; the BF16 id is a second view of the same memory for the RoPE field
            _cb(readers, R_ROWS, ttnn.fp8_e4m3, cfg.row_stride, 2 * TILE, extra=[(R_ROPE_RM, bf16)]),
            _cb(readers, R_KOUT, bf16, 2048, 2 * own * cfg.dht),
            _cb(readers, R_SCALE, fp32, 4096, 2 * cfg.scale_blocks),
            _cb(readers, R_LAT, bf16, 2048, cfg.vdht),
            _cb(readers, R_CTRL, bf16, 16, 4),
            _cb(readers, R_IDX, bf16, self.idx_scratch_bytes, 1),
            _cb(readers, R_HDR, bf16, hdr, 1),
        ] + (
            [ttnn.cb_descriptor_from_sharded_tensor(R_FRAMES, self._frames_tensor(chip))]
            if self.geometry is not None
            else []
        )

    @staticmethod
    def _selection_form(ranges, counts, at, source=None):
        """(defines, extra common runtime arguments) of a kernel whose common arguments end at index ``at``: the
        range form (ranges = (positions page address, starts page address, chip index): kernels/sm_dm.hpp
        SM_RANGES), the count page of its own (counts = its address: SM_COUNTS), the source form of a DFly2 draft
        row (source = (positions page address, starts page address, source page address, chip index):
        kernels/sm_dm.hpp SM_SOURCE), or none of them."""
        assert sum(v is not None for v in (ranges, counts, source)) <= 1, "one form of the selection at a time"
        if source is not None:
            return [("SM_SOURCE", f"{at}u")], [int(v) for v in source]
        if ranges is not None:
            return [("SM_RANGES", f"{at}u")], [int(v) for v in ranges]
        if counts is not None:
            return [("SM_COUNTS", f"{at}u")], [int(counts)]
        return [], []

    def _reader_kernels(
        self,
        kv,
        sel,
        layer,
        fidelity=ttnn.MathFidelity.LoFi,
        defines=(),
        ranges=None,
        counts=None,
        stamp=(),
        source=None,
    ):
        """The row reader and the converter on every reader core. ``fidelity`` is the converter's scale multiply:
        a power-of-two scale times a 4-bit significand is exact at any fidelity (tests/test_read_rows.py)."""
        named = self._reader_named()
        # an FP8 CB on the core requires a 32-bit DEST (program.cpp: "Fp8_e4m3 / Lf8 require fp32_dest_acc_en")
        compute = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
        modes = [_pd.UnpackToDestMode.Default] * 64
        modes[R_ROWS] = _pd.UnpackToDestMode.UnpackToDestFp32  # FP8 unpacks into a 32-bit DEST
        compute.unpack_to_dest_mode = _pd.VectorUnpackToDestMode(modes)
        form_defines, form_args = self._selection_form(ranges, counts, 3, source)
        if source is not None:
            form_defines = form_defines + [("SM_SOURCE_DROPS", f"{self._source_drops_address()}u")]
        return [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_reader.cpp",
                core_ranges=self.readers,
                compile_time_args=list(ttnn.TensorAccessorArgs(sel).get_compile_time_args()),
                named_compile_time_args=named,
                defines=list(defines)
                + ([("SM_FRAMES", "1")] if self.geometry is not None else [])
                + form_defines
                + list(stamp)
                + self._rstamp()
                # (the next own slab's rows requested before this slab's scales are copied: SM_READ_AHEAD)
                + ([("SM_READ_AHEAD", "1")] if os.environ.get("HY4_SM_READ_AHEAD") == "1" else [])
                + ([("SM_SCALE_FAST", "1")] if os.environ.get("HY4_SM_SCALE_FAST") == "1" else []),
                common_runtime_args=[kv.buffer_address(), sel.buffer_address(), layer] + form_args,
                config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
                **({"compiler_include_paths": [KV_STORE_KERNELS]} if self.geometry is not None else {}),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_convert.cpp",
                core_ranges=self.readers,
                named_compile_time_args=named,
                # (conv_batch: the scale multiply of a slab in DEST sections of 4 tiles, kernels/sm_convert.cpp
                # SM_CONV_BATCH; the same tiles bit for bit)
                defines=list(defines) + ([("SM_CONV_BATCH", str(self.conv_batch))] if self.conv_batch else []),
                config=compute,
            ),
        ]

    def _source_drops_address(self) -> int:
        """The DRAM address (bank 0: a one-page tensor) of the drop counter's page, the same on every chip."""
        return int(self.source_drops_page().buffer_address())

    def source_drops_page(self):
        """The drop counter's DRAM page (a mesh tensor [1, 1, 1, 16] uint32, word 0 the count), made on the first
        call."""
        if self.source_drops is None:
            self.source_drops = source_drops_tensor(self.device)
        return self.source_drops

    def read_source_drops(self, device_index: int = 0) -> int:
        """The source form's drop counter (kernels/sm_reader.cpp SM_SOURCE_DROPS) on one chip: token rows whose
        history was cut to keep a list within topk, summed over every launch in that form since the counter was made
        (spec 3.5: expected 0). A DRAM word: it survives a prefill pass and KV copies. None before the first program
        in the source form."""
        if self.source_drops is None:
            return None
        t = ttnn.to_torch(ttnn.get_device_tensors(self.source_drops)[device_index]).to(torch.int64) & 0xFFFFFFFF
        return int(t.reshape(-1)[0])

    def write_source_drops(self, values) -> None:
        """Host-write word 0 of the counter's page on every chip: values[chip] (the counter is set back with 0s;
        a test writes marks to see that the page survives a prefill pass)."""
        page = self.source_drops_page()
        chips = self.device.get_num_devices()
        assert len(values) == chips, (len(values), chips)
        shards = []
        for v in values:
            row = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
            v = int(v) & 0xFFFFFFFF
            row[0, 0, 0, 0] = v - (1 << 32) if v >= 1 << 31 else v
            shards.append(ttnn.from_torch(row, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, self.device.shape), page)
        ttnn.synchronize_device(self.device)

    # ---- the reader alone ------------------------------------------------------------------------------------
    def read_rows_program(self, kv, sel, out, layer: int, drop: bool = False, fidelity=ttnn.MathFidelity.LoFi):
        """out: [1, 1, users * topk, width] BF16 TILE in DRAM; row ``u * topk + i`` receives list entry i of
        user u (only slabs that hold a valid entry are written). ``drop``: read and convert, write nothing
        (stage timing)."""
        self.check_kv(kv)
        kernels = self._reader_kernels(kv, sel, layer, fidelity=fidelity)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_dump.cpp",
                core_ranges=self.readers,
                defines=[("SM_DROP", "1")] if drop else [],
                compile_time_args=list(ttnn.TensorAccessorArgs(sel).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
                named_compile_time_args=self._reader_named(),
                common_runtime_args=[sel.buffer_address(), out.buffer_address()],
                config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            )
        )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=self._reader_cbs(self.readers))

    def io_extra(self):
        """Tensors every program with the row reader needs in its io list beside its own."""
        return [self.frame_tables.tensor] if self.geometry is not None else []

    def read_only_program(self, kv, sel, layer: int, cores):
        """The row reader with nothing behind it, on any ``cores``: every chunk's rows are read from DRAM into L1
        and dropped. Chunk c of user u goes to core (u + c) % len(cores). Measures the row read rate."""
        cfg = self.cfg
        self.check_kv(kv)
        readers = core_set(cores)
        override = {"groups": len(cores), "converters": 1}
        named = [(k, override.get(k, v)) for k, v in self._reader_named()]
        rt = ttnn.RuntimeArgs()
        for b, (x, y) in enumerate(cores):
            rt[x][y] = [b]
        kernel = ttnn.KernelDescriptor(
            kernel_source=KERNEL_DIR + "sm_reader.cpp",
            core_ranges=readers,
            compile_time_args=list(ttnn.TensorAccessorArgs(sel).get_compile_time_args()),
            named_compile_time_args=named,
            defines=[("SM_READ_ONLY", "1"), ("SM_ROLE_FROM_ARGS", "1")],
            runtime_args=rt,
            common_runtime_args=[kv.buffer_address(), sel.buffer_address(), layer],
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
        )
        cbs = [
            _cb(readers, R_ROWS, ttnn.bfloat16, cfg.row_stride, 2 * TILE),
            _cb(readers, R_SCALE, ttnn.float32, 4096, cfg.scale_blocks),
            _cb(readers, R_CTRL, ttnn.bfloat16, 16, 4),
            _cb(readers, R_IDX, ttnn.bfloat16, self.idx_scratch_bytes, 1),
        ]
        return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)

    def read_rows(self, kv, sel, out, layer: int):
        return ttnn.generic_op([kv, sel, out] + self.io_extra(), self.read_rows_program(kv, sel, out, layer))

    # ---- attention -------------------------------------------------------------------------------------------
    @property
    def q_page_values(self) -> int:
        return self.cfg.dht * TINY_ROWS * TILE

    @property
    def out_page_values(self) -> int:
        """O tiles | max/sum tile | 64 bytes of status, in BF16 values."""
        return (self.cfg.vdht + 1) * TINY_ROWS * TILE + 32

    def attend_program(
        self,
        kv,
        sel,
        q,
        out,
        layer: int,
        fidelity=ttnn.MathFidelity.LoFi,
        convert_fidelity=ttnn.MathFidelity.LoFi,
        nop: bool = False,
        layer_io: LayerIo = None,
        chip=None,
        ranges=None,
        counts=None,
        source=None,
    ):
        """ranges (default None: the selection table as it is): (positions page address, starts page address, chip
        index): the RANGE form of the selection. A token row attends to the newest positions [max(start, top + 1 -
        topk), top] of its conversation, top = its own position (word u of the positions page: one DRAM page of 16
        uint32, 0xFFFFFFFF an idle row), start = word 8 + u of the starts page (the first position the layer has an
        entry for; the page's second half: kernels/sm_dm.hpp read_ranges); every kernel computes the chip's first stripe row and count from the two pages
        (kernels/sm_common.hpp row_range) and ``sel`` is not read (it only gives the accessor its arguments).
        counts (default None): the address of a count page of its own (one DRAM page of 16 uint32) read instead of
        the table's row 0; the id rows come from ``sel``.
        source (default None): (positions page address, starts page address, source page address, chip index): the
        SOURCE form of a DFly2 draft row (spec 3.5 "source row + own block"; kernels/sm_common.hpp source_list).
        ``sel`` is then the snapshot of the source pass's selection (row 0 its counts, row 1 + s source row s's
        stripe rows), and token row u reads table row 1 + src_u (word u of the source page, 0xFFFFFFFF none) up to
        its count, followed by the stripe rows of its block's positions [start_u, top_u] (start_u word 8 + u of the
        starts page: the block's first position; top_u word u of the positions page). A chip's list keeps at most
        topk entries: the history's tail is dropped first, and the readers count the rows cut (read_source_drops).
        8 token rows at most.
        q:   [1, 1, users * head_groups, q_page_values] BF16 ROW_MAJOR; page (u, g) = the absorbed queries of
                head group g of user u as DHt [8, 32] tiles (queries_to_pages).
        out: [1, 1, users * head_groups, out_page_values] BF16 ROW_MAJOR; page (u, g) = the partial of user u,
                heads 8g .. 8g + 7 (pages_to_partials).
        ``fidelity`` reaches the merges of partials only: the two matmuls of the flash-attention LLKs run their
        MVMUL at LoFi whatever the kernel's fidelity. ``nop``: every kernel returns at once (the launch alone).
        ``layer_io``: the program is a part of a layer program (LayerIo): q is not read, out receives the status
        pages only (and the partials with keep_out)."""
        cfg = self.cfg
        self.check_kv(kv)
        assert source is None or not self.rows, "the source form: 8 token rows (pages of 8 words)"
        hdr = 64 if source is None else HDR_SOURCE
        assert cfg.users == cfg.groups or (
            self.rows and cfg.users % cfg.groups == 0 and (layer_io is None or cfg.users == 2 * cfg.groups)
        ), "user u's partial ends on S-block u % groups; the layer form hands over one or two partials per attention core"
        layer_rows = layer_io is not None and self.rows
        roots = cfg.users // cfg.groups
        assert tuple(q.shape) == (1, 1, cfg.users * cfg.head_groups, self.q_page_values), tuple(q.shape)
        assert tuple(out.shape) == (1, 1, cfg.users * cfg.head_groups, self.out_page_values), tuple(out.shape)
        att, both = self.attention, self.both
        defines = ([("SM_NOP", "1")] if nop else []) + self.rows_defines
        defines += [("SM_LAYER_ROWS", "1")] if layer_rows else []
        if layer_io is not None and layer_io.mask is not None:
            defines += [("SM_MASK", f"{layer_io.mask}u")]

        named_a = (
            [
                ("cb_q", A_Q),
                ("cb_k", A_K),
                ("cb_mask", A_MASK),
                ("cb_ms_in", A_MS_IN),
                ("cb_out_in", A_OUT_IN),
                ("cb_send_o", A_SEND_O),
                ("cb_send_ms", A_SEND_MS),
                ("cb_final_o", A_FINAL_O),
                ("cb_final_ms", A_FINAL_MS),
            ]
            + ([("cb_empty", A_EMPTY)] if self.rows else [])
            + ([("cb_final2_o", A_FINAL2_O), ("cb_final2_ms", A_FINAL2_MS)] if layer_rows else [])
            + [
                ("cb_part_o", A_PART_O),
                ("cb_part_ms", A_PART_MS),
                ("cb_tmp_o", A_TMP_O),
                ("cb_tmp_ms", A_TMP_MS),
                ("cb_ctrl_a", A_CTRL),
                ("cb_hdr_io", A_HDR_IO),
                ("cb_hdr_k", A_HDR_K),
                ("users", cfg.users),
                ("groups", cfg.groups),
                ("converters", cfg.converters),
                ("head_groups", cfg.head_groups),
                ("chunk_rows", cfg.chunk_rows),
                ("dht", cfg.dht),
                ("vdht", cfg.vdht),
                ("x0_left", X0_LEFT),
                ("x0_right", X0_RIGHT),
                ("sem_ready", self.sem[SEM_READY]),
                ("sem_data", self.sem[SEM_DATA]),
                ("sem_err", self.sem[SEM_ERR]),
                ("sem_merge0", self.sem[SEM_MERGE]),
                ("sem_merge1", self.sem[SEM_MERGE + 1]),
                ("sem_merge2", self.sem[SEM_MERGE + 2]),
                ("tbl_krecv", 1),  # index of the coordinate table in the kernel's common runtime arguments
                ("tbl_io", 3),
                ("scale_fp32", int.from_bytes(struct.pack("<f", cfg.scale), "little")),
                ("dst_size", 8),
                ("empty_max_bf16", EMPTY_MAX_BF16),
            ]
        )
        named_r = self._reader_named()

        users, steps = cfg.users, 3
        # two chunks of K tiles on every attention core; on the readers it only fixes the address
        k_cb = _cb(both, A_K, ttnn.bfloat16, 2048, 2 * cfg.slabs * cfg.dht)
        if layer_io is None:
            final_cbs = [_tiny_cb(att, A_FINAL_O, roots * cfg.vdht), _tiny_cb(att, A_FINAL_MS, roots)]
            if self.rows:
                final_cbs.append(_tiny_cb(att, A_EMPTY, cfg.vdht + 1))
        else:
            tile = ttnn.Tile((TINY_ROWS, TILE))
            page = tile.get_tile_size(ttnn.bfloat16)
            final_cbs = []
            slots = [(A_FINAL_MS, 0, 1), (A_FINAL_O, page, cfg.vdht)]
            if layer_rows:
                part = (1 + cfg.vdht) * page
                slots += [(A_FINAL2_MS, part, 1), (A_FINAL2_O, part + page, cfg.vdht)]
            for index, offset, pages in slots:
                cb = ttnn.cb_descriptor_from_sharded_tensor(
                    index, layer_io.arena, address_offset=layer_io.final_offset + offset, total_size=pages * page
                )
                cb.core_ranges = att
                cb.format_descriptors = [
                    ttnn.CBFormatDescriptor(
                        buffer_index=index, data_format=ttnn.bfloat16, page_size=page, tile=ttnn.TileDescriptor(tile)
                    )
                ]
                final_cbs.append(cb)
            noc = lambda c: self.device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
            named_a += [
                ("l_qgo", layer_io.q_go),
                ("l_qland", layer_io.q_landing),
                ("l_local", layer_io.local_word),
                ("l_cgroup", layer_io.group_words),
                ("tbl_layer", 3 + len(self.coords)),
                ("l_grant", layer_io.push or 0),
            ]
        # Partials an attention core may hold before they are sent or merged: one per user. The layer form with 16
        # rows sizes the two buffers by what can be due on one S-block (its L1 is short): a partial is SENT for a
        # user whose relative index r = (block - user) mod 8 is not 0 (all but the block's `roots` users), and
        # held for a MERGE here only for a user with an even r (a block receives at step s when 2^(s + 1) divides
        # r: sm_common.hpp receives), half the users.
        n_send = users - roots if layer_rows else users
        n_part = users // 2 if layer_rows else users
        # (chip: in a mesh program, the chip whose frame tables lie under the readers' buffer)
        # (LayerIo(over=): the first of these that fit, in this order, lie in the arena's range)
        over_at, over_left = (0, 0) if layer_io is None or layer_io.over is None else layer_io.over["small"]
        if layer_io is not None and layer_io.over is not None:
            k_plain = k_cb
            k_cb = ttnn.cb_descriptor_from_sharded_tensor(
                A_K, layer_io.arena, address_offset=layer_io.over["k"], total_size=k_plain.total_size
            )
            k_cb.core_ranges = both
            k_cb.format_descriptors = k_plain.format_descriptors
        self.over_used = []

        def big(index, pages):
            nonlocal over_at, over_left
            plain = _tiny_cb(att, index, pages)
            if plain.total_size > over_left:
                return plain
            cb = ttnn.cb_descriptor_from_sharded_tensor(
                index, layer_io.arena, address_offset=over_at, total_size=plain.total_size
            )
            cb.core_ranges = att
            cb.format_descriptors = plain.format_descriptors
            self.over_used.append((index, over_at, plain.total_size))
            over_at, over_left = over_at + plain.total_size, over_left - plain.total_size
            return cb

        cb_q = big(A_Q, users * cfg.dht)
        cb_send_o = big(A_SEND_O, n_send * cfg.vdht)
        cb_part_o = big(A_PART_O, n_part * cfg.vdht)
        cbs = (
            ([k_cb] if self.k_first else [])
            + self._reader_cbs(self.readers, chip, hdr)
            + ([] if self.k_first else [k_cb])
            + [
                cb_q,
                _tiny_cb(att, A_MASK, users),
                # the merge partials' receive slots: one per (user, step); SM_ROWS: only the pairs in which one is due
                _tiny_cb(att, A_MS_IN, roots * RECEIVE_SLOTS if self.rows else users * steps),
                _tiny_cb(att, A_OUT_IN, (roots * RECEIVE_SLOTS if self.rows else users * steps) * cfg.vdht),
                cb_send_o,
                _tiny_cb(att, A_SEND_MS, n_send),
                *final_cbs,
                cb_part_o,
                _tiny_cb(att, A_PART_MS, n_part),
                _tiny_cb(att, A_TMP_O, cfg.vdht),
                _tiny_cb(att, A_TMP_MS, 1),
                _cb(att, A_CTRL, ttnn.bfloat16, 64, 1),
                _cb(att, A_HDR_IO, ttnn.bfloat16, hdr, 1),
                _cb(att, A_HDR_K, ttnn.bfloat16, hdr, 1),
            ]
        )

        sel_ct = list(ttnn.TensorAccessorArgs(sel).get_compile_time_args())
        io_ct = sel_ct + list(ttnn.TensorAccessorArgs(q).get_compile_time_args())
        io_ct += list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        io_defines, io_rt = (
            list(defines),
            [sel.buffer_address(), q.buffer_address(), out.buffer_address()] + self.coords,
        )
        if layer_io is not None:
            io_defines += [("SM_LAYER", "1")] + ([("SM_LAYER_OUT", "1")] if layer_io.keep_out else [])
            if layer_io.stamps is not None:
                io_defines += [("SM_STAMP", f"{layer_io.stamps}u")]
                # (HY4_SM_STAMP_LAST_GO=1: stamp 1 is the LAST source's go of the early query assembly, not the first)
                if os.environ.get("HY4_SM_STAMP_LAST_GO") == "1":
                    io_defines += [("SM_STAMP_LAST_GO", "1")]
            if layer_io.early:
                assert not layer_rows, "the early query assembly: 8 token rows"
                io_defines += [("SM_LAYER_EARLY", "1")]
            sender = noc(layer_io.sender_core)
            io_rt += [layer_io.own_group, sender.x, sender.y]
            for core in layer_io.merge_cores:
                io_rt += [noc(core).x, noc(core).y]
            if layer_io.push is not None:
                assert not layer_rows and layer_io.x4q is None, "the pushed partials: 8 token rows, whole partials"
                io_defines += [("SM_LAYER_PUSH", "1")]
            if layer_io.x4q is not None:
                assert not layer_rows and len(layer_io.merge_cores) == cfg.groups, "the pair pieces: 8 token rows"
                io_defines += [("SM_LAYER_X4Q", "1")]
                io_rt += [layer_io.x4q[0]] + layer_io.x4q[1]
        named_io = list(named_a)
        if layer_io is not None and layer_io.sender2 is not None:
            assert not layer_rows and layer_io.x4q is None and layer_io.push is None, "the second sender: the col form"
            s2 = noc(layer_io.sender2[0])
            named_io += [("tbl_s2", len(io_rt))]
            io_defines += [("SM_LAYER_S2", "1")]
            io_rt += [layer_io.sender2[1], s2.x, s2.y]
        k_defines, k_args = self._selection_form(ranges, counts, 1 + len(self.coords), source)
        io_form_defines, io_form_args = self._selection_form(ranges, counts, len(io_rt), source)
        io_defines, io_rt = io_defines + io_form_defines, io_rt + io_form_args
        # (measurement: the reader cores' stamps, kernels/sm_reader.cpp and sm_mcast.cpp SM_STAMP_R, in the same words
        # of their cores as the attention cores' io stamps)
        stamp_r = (
            [("SM_STAMP_R", f"{layer_io.stamps}u")] if layer_io is not None and layer_io.stamps is not None else []
        )
        fwd = [("SM_FWD_COUNTS", f"{self.fwd_counts}u")] if self.fwd_counts is not None else []
        # (the K relay of a two-converter S-block, HY4_SM_K_RELAY=1: the second converter core's slabs go through the
        # first one's sender; the relay memory is the layer's when it gives one, else a tensor of this piece's own)
        relay = []
        if self.k_relay:
            if layer_io is not None and layer_io.relay is not None:
                relay_at = layer_io.relay
            else:
                if self.relay_own is None:
                    from models.experimental.hy4_preview.fused.layer_common import transport as _tp

                    self.relay_own = _tp.core_buffer(
                        self.device,
                        [c for blk in self.blocks for c in blk.readers],
                        self.k_relay_bytes,
                        ttnn.uint32,
                        width=256,
                    )
                    ttnn.synchronize_device(self.device)
                from models.experimental.hy4_preview.fused.layer_common import transport as _tp

                relay_at = _tp.address(self.relay_own)
            assert relay_at % 64 == 0, relay_at
            relay = [("SM_K_RELAY", f"{relay_at}u")]
        kernels = self._reader_kernels(
            kv,
            sel,
            layer,
            fidelity=convert_fidelity,
            defines=defines,
            ranges=ranges,
            counts=counts,
            stamp=stamp_r,
            source=source,
        ) + [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_mcast.cpp",
                core_ranges=self.readers,
                compile_time_args=sel_ct,
                named_compile_time_args=named_r,
                defines=list(defines) + self.mcast_defines + k_defines + stamp_r + fwd + self._rstamp() + relay,
                common_runtime_args=[sel.buffer_address()] + self.coords + k_args,
                config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            ),
            *[
                kernel
                for cores, (k_noc, io_noc) in (
                    zip(self.att_half, ((ttnn.NOC.NOC_0, ttnn.NOC.NOC_1), (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)))
                    if self.split_noc
                    else [(att, (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1))]
                )
                for kernel in (
                    ttnn.KernelDescriptor(
                        kernel_source=KERNEL_DIR + "sm_krecv.cpp",
                        core_ranges=cores,
                        compile_time_args=sel_ct,
                        named_compile_time_args=named_a,
                        defines=defines
                        + k_defines
                        + (fwd + [("SM_FWD_TAKE", "9")] if fwd else [])
                        + (
                            [("SM_STAMP", f"{layer_io.stamps}u")]
                            if layer_io is not None and layer_io.stamps is not None
                            else []
                        ),
                        common_runtime_args=[sel.buffer_address()] + self.coords + k_args,
                        config=_dm(ttnn.DataMovementProcessor.RISCV_0, k_noc),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=KERNEL_DIR + "sm_attn_io.cpp",
                        core_ranges=cores,
                        compile_time_args=io_ct,
                        named_compile_time_args=named_io,
                        defines=io_defines + (fwd + [("SM_FWD_TAKE", "8")] if fwd else []),
                        common_runtime_args=io_rt,
                        config=_dm(ttnn.DataMovementProcessor.RISCV_1, io_noc),
                    ),
                )
            ],
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_attn.cpp",
                core_ranges=att,
                named_compile_time_args=named_a,
                defines=defines,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=False
                ),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    def attend(self, kv, sel, q, out, layer: int, **kwargs):
        return ttnn.generic_op(
            [kv, sel, q, out] + self.io_extra(), self.attend_program(kv, sel, q, out, layer, **kwargs)
        )

    # ---- host side of the attention tensors -----------------------------------------------------------------------
    def queries_to_pages(self, q_lat: torch.Tensor) -> torch.Tensor:
        """Absorbed queries [users, heads, width] (reference latent_queries, one row per head) -> the q tensor's
        pages [1, 1, users * head_groups, q_page_values] bf16."""
        cfg = self.cfg
        assert tuple(q_lat.shape) == (cfg.users, cfg.heads, cfg.width), tuple(q_lat.shape)
        groups = q_lat.to(torch.bfloat16).reshape(cfg.users * cfg.head_groups, cfg.heads_per_core, cfg.width)
        return torch.stack([pack_tiny(g) for g in groups])[None, None]

    def pages_to_partials(self, pages: torch.Tensor):
        """The out tensor [1, 1, users * head_groups, out_page_values] -> (O [users, heads, latent],
        m [users, heads], s [users, heads], status [users, head_groups, 4]: STATUS_MAGIC, wait flags (0 = no wait
        expired on the core), receive slots published, partials sent). ``self.last_ms`` keeps the raw max/sum
        tiles [users, head_groups, 8, 32]."""
        cfg = self.cfg
        pages = pages.reshape(cfg.users * cfg.head_groups, self.out_page_values).to(torch.bfloat16)
        tile = TINY_ROWS * TILE
        o, m, s, status, raw = [], [], [], [], []
        for page in pages:
            o.append(unpack_tiny(page[: cfg.vdht * tile], TINY_ROWS))
            ms = unpack_tiny(page[cfg.vdht * tile : (cfg.vdht + 1) * tile], TINY_ROWS)
            raw.append(ms.float())
            m.append(ms[:, MS_MAX_COL])
            s.append(ms[:, MS_SUM_COL])
            status.append(page[(cfg.vdht + 1) * tile :][:4].float())
        shape = (cfg.users, cfg.heads)
        self.last_ms = torch.stack(raw).reshape(cfg.users, cfg.head_groups, TINY_ROWS, TILE)
        return (
            torch.stack(o).reshape(*shape, cfg.latent).float(),
            torch.stack(m).reshape(shape).float(),
            torch.stack(s).reshape(shape).float(),
            torch.stack(status).reshape(cfg.users, cfg.head_groups, 4),
        )

    # ---- single-row append -------------------------------------------------------------------------------------
    def append_program(self, kv, rows, positions, layer: int, chip: int, core=(5, 0), stripe_block=128, chips=32):
        """rows: [users, 1, 1, 656] fp8_e4m3 ROW_MAJOR, the packed row of each user's new token (the prefill
        stack's pack); positions: uint32 [1, 1, 1, users]; ``chip`` is this chip's linear index in the stripe
        (4 * mesh row + mesh column). The row of user u is written when this chip owns positions[u]."""
        cfg = self.cfg
        self.check_kv(kv)
        assert rows.dtype == ttnn.fp8_e4m3 and rows.layout == ttnn.ROW_MAJOR_LAYOUT
        assert tuple(rows.shape) == (cfg.users, 1, 1, cfg.row_bytes), tuple(rows.shape)
        assert tuple(positions.shape) == (1, 1, 1, cfg.users) and positions.dtype == ttnn.uint32
        cores = core_set([core])
        named = [
            ("cb_row", 0),
            ("cb_pos", 1),
            ("users", cfg.users),
            ("row_bytes", cfg.row_bytes),
            ("row_stride", cfg.row_stride),
            ("rows_per_slot", cfg.rows_per_slot),
            ("slot_stride", cfg.num_layers),
            ("banks", self.banks),
            ("shard_rows", cfg.shard_rows),
            ("stripe_block", stripe_block),
            ("stripe_chips", chips),
        ]
        rt = ttnn.RuntimeArgs()
        rt[core[0]][core[1]] = [chip]
        kernel = ttnn.KernelDescriptor(
            kernel_source=KERNEL_DIR + "sm_append.cpp",
            core_ranges=cores,
            compile_time_args=list(ttnn.TensorAccessorArgs(rows).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(positions).get_compile_time_args()),
            named_compile_time_args=named,
            runtime_args=rt,
            common_runtime_args=[kv.buffer_address(), rows.buffer_address(), positions.buffer_address(), layer],
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
        )
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, cfg.row_stride, cfg.users),
            _cb(cores, 1, ttnn.bfloat16, 64, 1),
        ]
        return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)

    def append(self, kv, rows, positions, layer: int, chip: int, **kwargs):
        return ttnn.generic_op([rows, positions, kv], self.append_program(kv, rows, positions, layer, chip, **kwargs))

    # ---- launch cost ---------------------------------------------------------------------------------------------
    def nop_program(self, cores, dm: int = 1, compute: bool = False, cbs: int = 0, semaphores: int = 0):
        """Kernels that return at once on ``cores`` (a CoreRangeSet): ``dm`` data-movement kernels (1 or 2), a
        compute kernel, ``cbs`` circular buffers of one [8, 32] tile and ``semaphores`` semaphores. Its traced
        time is what a program of that shape costs before any kernel does anything."""
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_nop.cpp",
                core_ranges=cores,
                config=_dm(processor, noc),
            )
            for processor, noc in [
                (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
            ][:dm]
        ]
        if compute:
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL_DIR + "sm_nop.cpp",
                    core_ranges=cores,
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi),
                )
            )
        return ttnn.ProgramDescriptor(
            kernels=kernels,
            semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(semaphores)],
            cbs=[_tiny_cb(cores, i, 1) for i in range(cbs)],
        )
