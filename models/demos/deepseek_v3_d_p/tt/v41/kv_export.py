# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# dnij port (DS41F-0183): copied from tt-metal-1017-serve, branch sdawle/dsv41p_1017_tt-d-gen, commit fddc0529841,
# models/demos/deepseek_v3_d_p/tt/v41/kv_export.py;
# unchanged below this header except where marked "dnij port" (port plan: STUDY.md 5(c)).
"""DeepSeek-V4.1-Flash prefill -> decode KV hand-off (tt-blaze DS41F-0037 M2): the export caches in the decode ring's
contract layout and the ``KvChunkAddressTable`` that maps every (config, global layer, 32-row chunk, slot) the ring asks
for onto them.

The contract is the ring's (tt-blaze ``blaze/models/deepseek_v4_1_flash_4_GLX/kv_migration.py``), in config order::

    0  swa_window   layers 0, 1     bfp8 TILE  256-row window ring (position p at row p % 256)
    1  csa_unified  layers 2..39    bf16 RM    rows [0, 256) the window ring, row 256 + w = compressed entry w
    2  index_k      2/8/14/20 + 24/28/32/36   bfp8 TILE  row w = index key of entry w (unrotated)

What the prefill OWNS (it runs the encoder 0..19 and layer 20 KV-only):

    swa   [U * 2,  1, 256,     512] bfp8 TILE   layers 0, 1
    win   [U * 19, 1, 256,     512] bf16 RM     the window rings of layers 2..20
    zero  [1,      1, 256,     512] bf16 RM     never written: the decoder layers' (21..39) window chunks point here
    ent2  [U * 3,  1, S / 2,   512] bf16 RM     the entries of the ratio-2 KV sources 2 / 8 / 14
    ent1  [U,      1, S,       512] bf16 RM     layer 20's ratio-1 entries
    idx2  [U * 3,  1, S / 2,   128] bfp8 TILE   the index keys of 2 / 8 / 14
    idx1  [U,      1, S,       128] bfp8 TILE   layer 20's index keys

Consumers hold no rows of their own: the table points their entry chunks (and the Reindex layers' key chunks) at their
source's rows, and every decoder layer's entry chunks at layer 20's. No per-consumer copies on the prefill galaxy.

DS41F-0073 (``decoder=True``: the prefill builds all 40 layers, V41_PREFILL_DECODER=1): ``win`` holds the window rings of
EVERY compressed layer 2..39 (38), so the decoder layers' windows are migrated instead of starting empty, and the ring
replays only the prompt's last < 128 tokens (the hand-over boundary stays 128-aligned) instead of R >= 2541.

Every tensor is ``init_kvpe_cache``-allocated (DRAM ND-sharded in 32-row shards round-robin over the banks, replicated
over the mesh), so the chunk at (batch b, row r) of a tensor with ``rows`` rows per batch sits at
``flat = (b * rows + r) // 32``: bank ``flat % n_banks``, offset ``base + (flat // n_banks) * chunk_bytes`` -- the
V4-Flash ``kv_table.walk_linear`` formula. A 32-row chunk is one tile row (TILE) or 32 contiguous rows (RM).

Writes: after every chunk (the export is complete at every chunk boundary, so the per-layer acks are always truthful),
on device -- ``TtCSA._write_rm`` (update_padded_kv_cache) for the RM caches, ``fill_cache_for_user_`` for the tiles. The
window ring is the attention state's carry (the last 128 real tokens in order) at rows ``(E - 128) % 256``, E the
tokens so far; chunk boundaries are multiples of 128 (the prefill's 64-per-chip x sp alignment), so it is one block.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from loguru import logger

import ttnn

RING = 256
TILE = 32
HEAD_DIM = 512
INDEX_HEAD_DIM = 128
CHUNK_BYTES = {"swa_window": 16 * 1088, "csa_unified": 32 * 1024, "index_k": 4 * 1088}
GROUPS = ("swa_window", "csa_unified", "index_k")


def cp2_split() -> bool:
    """tt-blaze DS41F-0138 (V41_EXPORT_CP2=1): the ring splits every csa_unified / index_k cache by position over the two chips of a
    stage (unified row r -> chip (r // 8) % 2 at local row (r // 16) * 8 + r % 8; index key w -> chip (w // 1024) % 2 at local
    (w // 2048) * 1024 + w % 1024). The migration copies verbatim 32-row chunks, so the export is written CHIP-MAJOR (chip 0's
    local rows, then chip 1's) and the table's position axis is the ring's chip-major local row: p' = chip * half + local, half =
    the ring's `split_half` (half the replicated-equivalent rows per slot at the capacity S: (256 + S / ratio) // 2 for
    csa_unified, (S / ratio) // 2 for index_k). Same formula on both sides, independent of the tensors' padding."""
    import os

    return os.environ.get("V41_EXPORT_CP2") == "1"


def split_half(group: str, ratio: int, S: int) -> int:
    """The ring's chip-major half for a layer of compress ratio ``ratio``: (256 + P / ratio) // 2 with P = the RING's position
    capacity (its DSV4_MAX_POSITIONS, passed as V41_EXPORT_CP2_POSITIONS -- NOT this runner's MAXSEQ: 262144 vs the ring's 261120
    would shift chip 1's rows by 512), the same formula as the ring's kv_migration.split_half and the engine's kvm client
    row_ranges. One half per layer for every group."""
    import os

    del group
    P = int(os.environ.get("V41_EXPORT_CP2_POSITIONS") or S)
    return (RING + int(P) // int(ratio)) // 2


def index_split_chunk() -> int:
    """The ring's index-key chip-interleave block = 8 x its DSV41_INDEXER_SHARD_ROWS (64 on the 256k / 1M recipes -> 512 rows;
    the launcher passes it as V41_EXPORT_IDX_SHARD)."""
    import os

    return 8 * int(os.environ.get("V41_EXPORT_IDX_SHARD", "64"))


def _chip_major(rows_t, gran: int):
    """[1, 1, n, W] rows interleaved in ``gran``-row blocks over 2 chips -> [2, 1, n / 2, W] (chip 0's blocks, chip 1's), n a
    multiple of 2 * gran."""
    n, W = int(rows_t.shape[-2]), int(rows_t.shape[-1])
    assert n % (2 * gran) == 0, (n, gran)
    x = ttnn.reshape(rows_t, [n // (2 * gran), 2, gran, W])
    x = ttnn.permute(x, [1, 0, 2, 3])
    return ttnn.reshape(x, [2, 1, n // 2, W])


def config_name(group: str) -> str:
    """``0_swa_window`` ...: the decode ring's config names (tt-blaze ``deepseek_v4_1_flash_4_GLX/kv_migration.config_name``);
    name-sorted ids == contract order. tt-llm-engine pairs configs by index; tt-d-gen's KV Manager pairs them by name and
    rejected the list-built "0" / "1" / "2" ("name-to-id mismatch across the loaded tables")."""
    return f"{GROUPS.index(group)}_{group}"


def table_host() -> str:
    """The host tag of every chip in the table. ``PREFILL_V41_TABLE_HOST=hostname``: ``host-<crc32(hostname) & 0x7fffffff>``,
    the tag tt-d-gen's KV Manager derives from ``KV_MANAGER_TABLE_HOST`` and blaze's ring tables carry. Default
    ``placeholder``: ``host-00000000``, what every tt-llm-engine run so far used (its single-rank endpoint maps any tag to
    its one rank, but the real-tag path partitions differently, so the validated default is kept)."""
    import os
    import socket
    import zlib

    mode = os.environ.get("PREFILL_V41_TABLE_HOST", "placeholder")
    if mode == "placeholder":
        return "host-00000000"
    if mode == "hostname":
        return f"host-{zlib.crc32(socket.gethostname().encode()) & 0x7FFFFFFF:08x}"
    raise ValueError(f"PREFILL_V41_TABLE_HOST={mode!r}: expected placeholder or hostname")


def zero_slot_mode() -> str:
    """``V41_EXPORT_ZERO_SLOT``: how ``zero_slot`` / ``zero_windows`` zero ONE user of a multi-user export (num_users > 1;
    a single user always takes ``zero_all``). ``range`` (default, DS41F-0178 12-06): one page-range DRAMZeroFill a tensor.
    ``loop``: the per-batch, per-piece update loop (before 12-06; ~440 ms a 1M slot on a Galaxy)."""
    mode = os.environ.get("V41_EXPORT_ZERO_SLOT", "range")
    if mode not in ("range", "loop"):
        raise ValueError(f"V41_EXPORT_ZERO_SLOT={mode!r}: expected range or loop")
    return mode


def _roles(cfg):
    return {L: cfg.role(L) for L in range(cfg.n_layers)}


@dataclass
class V41KvExport:
    swa: object
    win: object
    zero: object
    ent2: object
    ent1: object
    idx2: object
    idx1: object
    num_users: int
    max_seq_len: int
    sources2: tuple  # (2, 8, 14)
    n_win: int = 19  # window rings held: layers 2..20, or 2..39 with the decoder (DS41F-0073)
    # the KV table's slot count when it differs from the physical slots (PREFILL_V41_ALIAS_SLOTS: one prefilled slot fanned out
    # to every ring slot -- the engine asserts the remote and local tables have the same num_slots); 0 = num_users
    table_slots: int = 0

    def tensors(self) -> dict:
        return dict(
            swa=self.swa, win=self.win, zero=self.zero, ent2=self.ent2, ent1=self.ent1, idx2=self.idx2, idx1=self.idx1
        )

    # the export batch index of each owned (slot, layer)
    def swa_batch(self, slot, L):
        return slot * 2 + L

    def win_batch(self, slot, L):
        assert 2 <= L < 2 + self.n_win, (L, self.n_win)
        return slot * self.n_win + (L - 2)

    @property
    def decoder(self) -> bool:
        return self.n_win > 19

    def ent_batch(self, slot, src):
        return (slot * 3 + self.sources2.index(src)) if src in self.sources2 else slot

    def zero_slot(self, slot: int) -> None:
        """Zero ONE user's export rows before its new request (DS4F-0271), leaving the other slots' hand-offs intact. The
        per-user batches are contiguous (slot-major, ``init_kvpe_cache``); each batch gets a zero block written on device.
        Single user: the whole-tensor ``zero_all``."""
        if self.num_users == 1:
            return self.zero_all()
        self._zero_batches(slot, [name for name in self.tensors() if name != "zero"])

    def zero_windows(self, slot: int) -> None:
        """Zero ONE user's window rings (``swa`` + ``win``) only: the state ``zero_slot`` leaves them in, for a prefix-reuse
        resume that keeps the slot's entry rows (H1; port plan: v41ax_logs/prefill_reuse_design.md on host 29, 2026-11-11).
        """
        if self.num_users == 1:
            from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import DRAMZeroFill

            DRAMZeroFill.op(self.swa)
            DRAMZeroFill.op(self.win)
            return
        self._zero_batches(slot, ["swa", "win"])

    def _zero_batches(self, slot: int, names) -> None:
        if zero_slot_mode() == "range":
            return self._zero_batches_range(slot, names)
        tensors = self.tensors()
        for name in names:
            t = tensors[name]
            per = int(t.shape[0]) // self.num_users
            rows, width = int(t.shape[2]), int(t.shape[3])
            dev = t.device()
            # zero blocks: TILE up to 8192 rows (fill_cache_for_user_ at update_idx), RM the largest of 128 / 64 / 32 rows
            # dividing the slab (update_padded_kv_cache lands on local row r with kv_actual_global = r * sp)
            tiled = t.layout == ttnn.TILE_LAYOUT
            piece = min(rows, 8192) if tiled else next(p for p in (128, 64, TILE) if rows % p == 0)
            while rows % piece:
                piece //= 2
            z = ttnn.from_torch(
                torch.zeros(1, 1, piece, width),
                dtype=t.dtype if tiled else ttnn.bfloat16,
                layout=t.layout,
                device=dev,
                mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            )
            sp = int(dev.shape[0])
            for b in range(slot * per, (slot + 1) * per):
                for r in range(0, rows, piece):
                    if tiled:
                        ttnn.kv_cache.fill_cache_for_user_(t, z, b, update_idx=r)
                    else:
                        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                            t, z, slot_idx=b, layer_idx=0, num_layers=1, kv_actual_global=r * sp, cluster_axis=0
                        )
            ttnn.deallocate(z)

    def _zero_batches_range(self, slot: int, names) -> None:
        """DS41F-0178 (12-06, 2 prefill slots): ONE page-range ``DRAMZeroFill`` a tensor. A user's batches are contiguous
        (user-major, ``init_kvpe_cache``), so slot ``s`` is the logical page run ``[s * per * P, (s + 1) * per * P)``,
        P = pages of one batch. The per-batch, per-piece loop below it cost ~21,700 dispatches (~440 ms) on every
        request's chunk 0 of a 1M two-slot runner. The buffer's page count must be the logical one (no ND-shard padding),
        or the run would not be the slot's rows."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import DRAMZeroFill

        tensors = self.tensors()
        for name in names:
            t = tensors[name]
            b, rows, width = int(t.shape[0]), int(t.shape[2]), int(t.shape[3])
            tiled = t.layout == ttnn.TILE_LAYOUT
            pages = int(t.shape[1]) * ((rows // TILE) * (width // TILE) if tiled else rows)
            total = int(t.buffer_num_pages())
            if b % self.num_users or total != b * pages:
                raise ValueError(
                    f"export {name} {tuple(t.shape)} {t.layout}: {total} buffer pages, expected {b} batches x {pages} "
                    f"logical pages over {self.num_users} users -- not a user-major contiguous page run"
                )
            per = b // self.num_users
            DRAMZeroFill.op_range(t, slot * per * pages, per * pages)

    def zero_all(self) -> None:
        """DS4F-0271: no row of a previous request survives into the next one (the migrate's row range is one range for
        every layer, so a ratio-2 layer's rows past its real entries are copied too)."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import DRAMZeroFill

        for t in self.tensors().values():
            DRAMZeroFill.op(t)


def allocate_v41_kv_export(
    mesh_device, cfg, *, max_seq_len: int, num_users: int = 1, mesh_shape=None, sp_axis: int = 0, decoder: bool = False
):
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache

    mesh_shape = list(mesh_shape or mesh_device.shape)
    sp = int(mesh_shape[sp_axis])
    roles = _roles(cfg)
    sources2 = tuple(L for L in range(cfg.first_decoder_layer) if roles[L].mode == "full")
    assert sources2 == (2, 8, 14), sources2
    assert max_seq_len % (2 * TILE) == 0, max_seq_len

    def alloc(rows, width, layers, dtype, layout, users=num_users):
        return init_kvpe_cache(
            kvpe_cache_head_dim=width,
            mesh_device=mesh_device,
            seq_len=rows * sp,  # replicated over SP: every chip holds `rows`
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=layers,
            num_users=users,
            dtype=dtype,
            layout=layout,
        )

    n_win = (cfg.n_layers if decoder else cfg.first_decoder_layer + 1) - 2  # compressed layers 2.. that hold a window
    exp = V41KvExport(
        swa=alloc(RING, HEAD_DIM, 2, ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
        win=alloc(RING, HEAD_DIM, n_win, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        zero=alloc(RING, HEAD_DIM, 1, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, users=1),
        ent2=alloc(max_seq_len // 2, HEAD_DIM, 3, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ent1=alloc(max_seq_len, HEAD_DIM, 1, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        idx2=alloc(max_seq_len // 2, INDEX_HEAD_DIM, 3, ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
        idx1=alloc(max_seq_len, INDEX_HEAD_DIM, 1, ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
        num_users=int(num_users),
        max_seq_len=int(max_seq_len),
        sources2=sources2,
        n_win=int(n_win),
    )
    logger.info(
        f"[v41 kv export] {', '.join(f'{k} {tuple(t.shape)}' for k, t in exp.tensors().items())}"
        + (f"; zero_slot {zero_slot_mode()} (V41_EXPORT_ZERO_SLOT)" if int(num_users) > 1 else "")
    )
    return exp


# ---- per-chunk writes ----------------------------------------------------------------------------------------------------
def _carry_ring_block(state, kv_actual: int):
    """(ring row of the carry's first row, the [1, 1, 128, 512] TILE carry) -- the last 128 real tokens in order."""
    assert kv_actual % 128 == 0, f"a hand-over chunk boundary must be a multiple of 128 tokens (at {kv_actual})"
    return (kv_actual - 128) % RING, state.sliding_carry


def export_chunk(exp: V41KvExport, pf, slot: int, start: int, end: int, decoder=None) -> None:
    """Write the rows chunk [start, end) produced into the export caches (after ``pf._chunk``). ``pf`` is the
    ``V41Prefill``; its states already include the chunk. ``decoder`` False (DS41F-0073 marked decoder chunks: a KV-only
    chunk) skips the decoder layers 21..39, whose states the chunk did not touch: their window rings are written by decoder
    chunks only (zero until then, as after zero_slot)."""
    E = int(end)
    for blk in pf.blocks:
        L, attn, st = blk.layer, blk.attn, blk.state
        if decoder is False and L > pf.cfg.first_decoder_layer:
            continue
        r = pf.cfg.role(L)
        row0, carry = _carry_ring_block(st, E)
        if r.mode == "swa":
            blockt = carry if carry.dtype == ttnn.bfloat8_b else ttnn.typecast(carry, ttnn.bfloat8_b)
            ttnn.kv_cache.fill_cache_for_user_(exp.swa, blockt, exp.swa_batch(slot, L), update_idx=row0)
            if blockt is not carry:
                ttnn.deallocate(blockt)
            continue
        _write_window(exp, attn, carry, exp.win_batch(slot, L), row0)
        if r.mode == "full":  # 2 / 8 / 14 at ratio 2; layer 20 (ratio 1) when it is a block (DS41F-0073)
            ent, idx = (exp.ent2, exp.idx2) if r.compress_ratio == 2 else (exp.ent1, exp.idx1)
            _export_entries(
                exp, attn, st, slot, L, start, end, ratio=r.compress_ratio, ent=ent, idx=idx, chunk=pf.chunk
            )
    if pf.kv_attn is not None:
        L, attn, st = pf.kv_only_layer, pf.kv_attn, pf.kv_state
        row0, carry = _carry_ring_block(st, E)
        _write_window(exp, attn, carry, exp.win_batch(slot, L), row0)
        _export_entries(exp, attn, st, slot, L, start, end, ratio=1, ent=exp.ent1, idx=exp.idx1, chunk=pf.chunk)


def _write_window(exp, attn, carry, batch, row0):
    if not cp2_split():
        attn._write_rm(exp.win, carry, batch, row0)
        return
    # DS41F-0138: the 128-row carry (row0 a multiple of 128) is 64 local rows on each chip at local row0 / 2
    halves = _chip_major(carry, 8)
    for c in range(2):
        h = ttnn.slice(halves, [c, 0, 0, 0], [c + 1, 1, 64, HEAD_DIM])
        attn._write_rm(exp.win, h, batch, c * (RING // 2) + row0 // 2)
        ttnn.deallocate(h)
    ttnn.deallocate(halves)


def _export_entries(exp, attn, st, slot, L, start, end, *, ratio, ent, idx, chunk):
    e0, e1 = int(start) // ratio, -(-int(end) // ratio)
    # A FULL chunk's whole tiles even for a ragged chunk (DS41F-0037 10-11): one slice / write shape per chunk width, so a
    # prompt whose length is not a chunk multiple builds no new programs (a ragged-length shape cost ~3 s of export at
    # 64K). The rows past `end` lie past the prompt -- never migrated, and a next chunk overwrites them. Clamped to the
    # export's per-slot capacity (MAXSEQ a chunk multiple keeps the clamp a no-op).
    n = -(-max(e1 - e0, int(chunk) // ratio) // TILE) * TILE
    n = min(n, exp.max_seq_len // ratio - e0)
    b = exp.ent_batch(slot, L)
    rows = ttnn.slice(st.compressed_kv, [0, 0, e0, 0], [1, 1, e0 + n, HEAD_DIM])
    keys = ttnn.slice(st.index_k, [0, 0, e0, 0], [1, 1, e0 + n, INDEX_HEAD_DIM])
    k8 = ttnn.typecast(keys, ttnn.bfloat8_b)
    ttnn.deallocate(keys)
    _write_entry_rows(exp, attn, b, e0, n, rows, k8, ratio=ratio, ent=ent, idx=idx)
    ttnn.deallocate(rows)
    ttnn.deallocate(k8)


def _write_entry_rows(exp, attn, b, e0, n, rows, k8, *, ratio, ent, idx):
    """``rows`` [1, 1, n, 512] (TILE bf16) / ``k8`` [1, 1, n, 128] (bfp8) as entries / index keys [e0, e0 + n) of export batch
    ``b``, in the export's layout (plain, or DS41F-0138's chip-major halves). The caller owns (and frees) both inputs.
    """
    if not cp2_split():
        attn._write_rm(ent, rows, b, e0)
        ttnn.kv_cache.fill_cache_for_user_(idx, k8, b, update_idx=e0)
    elif os.environ.get("V41_EXPORT_CP2_IDX", "1") == "0":
        # DS41F-0138 (2026-11-02): the ring's KV split with the index keys REPLICATED (DSV41_CSA_CP2_IDX=0 -- the index split is
        # the open defect at 32k): entry rows chip-major as below, the index keys unsplit at their global rows
        S2 = exp.max_seq_len // ratio // 2
        assert e0 % 16 == 0 and n % 16 == 0, (e0, n)
        ent_c = _chip_major(rows, 8)
        for c in range(2):
            er = ttnn.slice(ent_c, [c, 0, 0, 0], [c + 1, 1, n // 2, HEAD_DIM])
            attn._write_rm(ent, er, b, c * S2 + e0 // 2)
            ttnn.deallocate(er)
        ttnn.deallocate(ent_c)
        ttnn.kv_cache.fill_cache_for_user_(idx, k8, b, update_idx=e0)
    else:
        # DS41F-0138: chip-major export -- entry rows [e0, e0 + n) are 8-row-interleaved over the chips, the index keys in
        # 1024-row blocks (e0 and n are chunk multiples: >= 2048 at ratio 2); each chip's part lands at c * S2 + e0 / 2
        S2 = exp.max_seq_len // ratio // 2
        ic = index_split_chunk()
        # dnij port (DS41F-0183): a 5,120-token chunk at ratio 2 is e0 = 2560 k, n = 2560 -- not a multiple of 2 x ic (1024
        # with V41_EXPORT_IDX_SHARD=64), which the two-half key write below needs (it asserted here). Such a chunk's keys go
        # out one ic-row block at a time (_write_idx_blocks); an aligned chunk keeps the two writes (same ops as before).
        # The entries' 8-row interleave only needs e0 and n on 16 rows.
        assert e0 % 16 == 0 and n % 16 == 0, (e0, n)
        ent_c = _chip_major(rows, 8)
        for c in range(2):
            er = ttnn.slice(ent_c, [c, 0, 0, 0], [c + 1, 1, n // 2, HEAD_DIM])
            attn._write_rm(ent, er, b, c * S2 + e0 // 2)
            ttnn.deallocate(er)
        ttnn.deallocate(ent_c)
        _write_keys_cp2(idx, k8, b, e0, n, ic, S2)  # (DS41F-0183 lean 3: the key half, shared with _write_entry_halves)


def _write_keys_cp2(idx, k8, b, e0, n, ic, S2):
    """The index-key half of _write_entry_rows' CP2 branch (unchanged ops; the entry writes it used to interleave with
    go to a different tensor, so the order does not change any byte)."""
    if e0 % (2 * ic) == 0 and n % (2 * ic) == 0:
        idx_c = _chip_major(k8, ic)
        for c in range(2):
            kr = ttnn.slice(idx_c, [c, 0, 0, 0], [c + 1, 1, n // 2, INDEX_HEAD_DIM])
            ttnn.kv_cache.fill_cache_for_user_(idx, kr, b, update_idx=c * S2 + e0 // 2)
            ttnn.deallocate(kr)
        ttnn.deallocate(idx_c)
    else:
        _write_idx_blocks(idx, k8, b, e0, n, ic, S2)


def _write_entry_halves(exp, attn, b, e0, n, halves, k8, *, ratio, ent, idx, host_keys=None):
    """DS41F-0183 lean restore 3 (CP2 only): _write_entry_rows for a host-prefix RESTORED chunk whose entry rows come
    from the record already in the export's chip-major order -- ``halves`` [h0, h1], each [1, 1, n / 2, 512] bf16
    ROW_MAJOR (what _chip_major(rows, 8)'s halves become after _write_rm's TILE -> ROW_MAJOR: exact moves), written by
    the writer's update_padded_kv_cache pieces; the keys as _write_entry_rows (``k8`` bfp8 TILE). Consumes ``halves``.
    ``host_keys`` (DS41F-0178 DNIJ_RESTORE_XK): the record's keys in ``idx_chip_order`` instead of ``k8`` (then None),
    written one fill a chip by ``_write_keys_runs`` (consumed).
    """
    assert cp2_split() and os.environ.get("V41_EXPORT_CP2_IDX", "1") != "0", "lean restore 3: the CP2 split export only"
    S2 = exp.max_seq_len // ratio // 2
    ic = index_split_chunk()
    assert e0 % 16 == 0 and n % 16 == 0, (e0, n)
    for c in range(2):
        h, row = halves[c], c * S2 + e0 // 2
        piece = attn._piece_rows(n // 2, row, int(ent.shape[2]))
        pieces = (
            [h]
            if piece == n // 2
            else [
                ttnn.slice(h, [0, 0, j * piece, 0], [1, 1, (j + 1) * piece, HEAD_DIM]) for j in range(n // 2 // piece)
            ]
        )
        try:
            attn._write_rm_pieces(ent, pieces, b, row)
        finally:
            for p in pieces:
                ttnn.deallocate(p)
            if h.is_allocated():
                ttnn.deallocate(h)
    if host_keys is not None:
        _write_keys_runs(idx, host_keys, b, e0, n, ic, S2)
    else:
        _write_keys_cp2(idx, k8, b, e0, n, ic, S2)


def idx_block_writes(e0: int, n: int, ic: int, S2: int) -> list:
    """dnij port (DS41F-0183): the (k8 rows [lo, hi), export row) writes of index keys [e0, e0 + n) under the ring's index split:
    key w sits on chip (w // ic) % 2 at local row (w // (2 ic)) ic + w % ic (tt-blaze kv_migration.local_extent_rows: block j
    of ic rows to chip j % 2), i.e. export row chip x S2 + local. The range is cut at every ic-row block boundary: each piece is
    one chip's contiguous rows. Device-free (the host test checks it against the ring's map row by row)."""
    assert e0 % TILE == 0 and n % TILE == 0 and ic % TILE == 0, (e0, n, ic)
    out, w = [], int(e0)
    while w < e0 + n:
        stop = min((w // ic + 1) * ic, e0 + n)
        chip, local = (w // ic) % 2, (w // (2 * ic)) * ic + w % ic
        out.append((w - e0, stop - e0, chip * S2 + local))
        w = stop
    return out


def idx_chip_runs(e0: int, n: int, ic: int, S2: int) -> list:
    """DS41F-0178 (12-14, restore keys by chip): ``idx_block_writes``' blocks grouped by the chip they land on, in order of
    first appearance: [(export row, [(lo, hi), ...])], one entry a chip. A chip's blocks are contiguous in the export (its
    local rows follow each other: block w // ic of the same parity -> local (w // 2 ic) ic + w % ic), so a key slab ordered
    chip by chip -- each chip's blocks back to back -- is written with ONE fill a chip instead of one a block. Asserted here
    (a gap raises). Device-free; the host test checks it row by row against ``idx_block_writes``."""
    runs = {}
    for lo, hi, row in idx_block_writes(e0, n, ic, S2):
        chip = row // S2
        r = runs.setdefault(chip, [row, row, []])
        if r[1] != row:
            raise AssertionError(f"idx_chip_runs: chip {chip} blocks not contiguous at e0={e0} n={n} ({r[1]} != {row})")
        r[1] = row + (hi - lo)
        r[2].append((lo, hi))
    return [(r[0], r[2]) for r in runs.values()]


def idx_chip_order(e0: int, n: int, ic: int, S2: int) -> list:
    """The row order of ``idx_chip_runs`` (k8 row indices, chip by chip): a permutation of range(n)."""
    return [w for _, blocks in idx_chip_runs(e0, n, ic, S2) for lo, hi in blocks for w in range(lo, hi)]


def _write_keys_runs(idx, keys_rm, b, e0, n, ic, S2):
    """DS41F-0178 (12-14, DNIJ_RESTORE_XK): a RESTORED chunk's index keys [e0, e0 + n) from the record, already in
    ``idx_chip_order`` (``keys_rm`` [1, 1, n, 128] bf16 ROW_MAJOR, consumed): tilize + bfp8 once, then ONE fill a chip
    (2) instead of ``_write_idx_blocks``' slice + fill a block (5 for a 5,120-token chunk at ratio 2). Same bytes: bfp8_b
    shares an exponent only within a row's 16-value group, so a row encodes alike wherever it sits, and every run starts on
    a 32-row (tile) boundary of the export, as each block did."""
    t = ttnn.to_layout(keys_rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(keys_rm)
    k8 = ttnn.typecast(t, ttnn.bfloat8_b)
    ttnn.deallocate(t)
    try:
        off = 0
        for row, blocks in idx_chip_runs(e0, n, ic, S2):
            cnt = sum(hi - lo for lo, hi in blocks)
            piece = k8 if (off, cnt) == (0, n) else ttnn.slice(k8, [0, 0, off, 0], [1, 1, off + cnt, INDEX_HEAD_DIM])
            ttnn.kv_cache.fill_cache_for_user_(idx, piece, b, update_idx=row)
            if piece is not k8:
                ttnn.deallocate(piece)
            off += cnt
    finally:
        ttnn.deallocate(k8)


def _write_idx_blocks(idx, k8, b, e0, n, ic, S2):
    """dnij port (DS41F-0183): index keys [e0, e0 + n) (``k8`` [1, 1, n, 128] bfp8 TILE, not consumed) into export batch ``b``,
    one ic-row block piece at a time (``idx_block_writes``): the CP2 key write for an e0 / n that are not 2 x ic aligned.
    """
    for lo, hi, row in idx_block_writes(e0, n, ic, S2):
        piece = k8 if (lo, hi) == (0, n) else ttnn.slice(k8, [0, 0, lo, 0], [1, 1, hi, INDEX_HEAD_DIM])
        ttnn.kv_cache.fill_cache_for_user_(idx, piece, b, update_idx=row)
        if piece is not k8:
            ttnn.deallocate(piece)


# ---- prefill-side prefix reuse (H1, V41_PREFILL_PREFIX_REUSE=1, tt/v41/prefix_reuse.py; plan: v41ax_logs/prefill_reuse_design.md) --
# A resumed prompt must leave the export as a cold prefill would: zero_slot at chunk 0, then every chunk's export_chunk. The
# entry / key rows of the skipped chunks are already there (same ids, same chunk partition); what differs is (a) the window
# rings, which hold only the LAST carry -- zero_windows + export_windows at the resume point -- and (b) rows past the new prompt
# that an older, longer prompt wrote -- zero_export_rows over [from, the slot's high-water mark), through the export's own
# writers (same layouts, same programs as export_chunk's), fed by the zero blocks of export_zero_blocks.
def _ring_row0(end: int) -> int:
    assert int(end) % 128 == 0, f"a hand-over chunk boundary must be a multiple of 128 tokens (at {end})"
    return (int(end) - 128) % RING


def export_windows(exp: V41KvExport, pf, slot: int, end: int, carries=None) -> None:
    """The window rings export_chunk writes for a chunk ending at ``end``, from ``carries`` (one carry tensor per attention
    state, in ``prefix_reuse.carry_states`` order: the blocks, then the KV-only layer) or, None, the live states."""
    row0 = _ring_row0(end)
    i = 0
    wb = getattr(pf, "window_blocks", None)  # DS41F-0073 marked decoder chunks: layers 0..20 (carry_states' blocks)
    for blk in wb() if wb is not None else pf.blocks:
        L, attn = blk.layer, blk.attn
        carry = blk.state.sliding_carry if carries is None else carries[i]
        i += 1
        if pf.cfg.role(L).mode == "swa":
            blockt = carry if carry.dtype == ttnn.bfloat8_b else ttnn.typecast(carry, ttnn.bfloat8_b)
            ttnn.kv_cache.fill_cache_for_user_(exp.swa, blockt, exp.swa_batch(slot, L), update_idx=row0)
            if blockt is not carry:
                ttnn.deallocate(blockt)
            continue
        _write_window(exp, attn, carry, exp.win_batch(slot, L), row0)
    if pf.kv_attn is not None:
        carry = pf.kv_state.sliding_carry if carries is None else carries[i]
        _write_window(exp, pf.kv_attn, carry, exp.win_batch(slot, pf.kv_only_layer), row0)


def export_entry_rows(exp: V41KvExport, pf, slot: int, start: int, end: int) -> None:
    """export_chunk's entry / key writes for chunk [start, end) WITHOUT the window rings, from the current slot's states:
    prefix reuse H2 repacks a chunk restored from the host store with the export's own ``_export_entries`` (the CP2 chip-major
    halves and the bfp8 keys are those of a computed chunk by construction). The windows are written once the burst's end
    (or the resume point) is known: export_windows."""
    for blk in pf.blocks:
        r = pf.cfg.role(blk.layer)
        if r.mode == "full":
            ent, idx = (exp.ent2, exp.idx2) if r.compress_ratio == 2 else (exp.ent1, exp.idx1)
            _export_entries(
                exp,
                blk.attn,
                blk.state,
                slot,
                blk.layer,
                start,
                end,
                ratio=r.compress_ratio,
                ent=ent,
                idx=idx,
                chunk=pf.chunk,
            )
    if pf.kv_attn is not None:
        _export_entries(
            exp,
            pf.kv_attn,
            pf.kv_state,
            slot,
            pf.kv_only_layer,
            start,
            end,
            ratio=1,
            ent=exp.ent1,
            idx=exp.idx1,
            chunk=pf.chunk,
        )


def _entry_sources(exp: V41KvExport, pf):
    """(layer, attention, compress ratio, entries tensor, keys tensor) of every layer export_chunk writes entries for."""
    out = []
    for blk in pf.blocks:
        r = pf.cfg.role(blk.layer)
        if r.mode == "full":
            ent, idx = (exp.ent2, exp.idx2) if r.compress_ratio == 2 else (exp.ent1, exp.idx1)
            out.append((blk.layer, blk.attn, r.compress_ratio, ent, idx))
    if pf.kv_attn is not None:
        out.append((pf.kv_only_layer, pf.kv_attn, 1, exp.ent1, exp.idx1))
    return out


def export_zero_blocks(exp: V41KvExport, pf) -> dict:
    """ratio -> (entries [1, 1, C / ratio, 512] bf16 TILE, keys [1, 1, C / ratio, 128] bfp8 TILE) of zeros, replicated: the
    inputs zero_export_rows writes. Allocate BEFORE any trace-island capture (DS41F-0037 10-10 21:25)."""
    dev = exp.ent1.device()
    out = {}
    for _L, _attn, ratio, _ent, _idx in _entry_sources(exp, pf):
        if ratio in out:
            continue
        n = int(pf.chunk) // ratio
        out[ratio] = tuple(
            ttnn.from_torch(
                torch.zeros(1, 1, n, width),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            )
            for width, dtype in ((HEAD_DIM, ttnn.bfloat16), (INDEX_HEAD_DIM, ttnn.bfloat8_b))
        )
    return out


def zero_export_rows(exp: V41KvExport, pf, slot: int, pos0: int, pos1: int, zeros: dict) -> int:
    """Zero the entry / key rows of positions [pos0, pos1) (chunk multiples) of ``slot`` in every entry-carrying layer, one
    chunk-width block at a time through the export's own writer (``_write_entry_rows``): what zero_slot left there before a
    cold prefill's chunks. Returns the number of block writes."""
    C = int(pf.chunk)
    assert pos0 % C == 0 and pos1 % C == 0, (pos0, pos1, C)
    n_writes = 0
    for L, attn, ratio, ent, idx in _entry_sources(exp, pf):
        rows, k8 = zeros[ratio]
        b = exp.ent_batch(slot, L)
        for p in range(int(pos0), min(int(pos1), exp.max_seq_len), C):
            e0 = p // ratio
            n = min(C // ratio, exp.max_seq_len // ratio - e0)
            if n == C // ratio:
                _write_entry_rows(exp, attn, b, e0, n, rows, k8, ratio=ratio, ent=ent, idx=idx)
            else:  # the export's capacity ends inside this block (MAXSEQ not a chunk multiple)
                r_n = ttnn.slice(rows, [0, 0, 0, 0], [1, 1, n, HEAD_DIM])
                k_n = ttnn.slice(k8, [0, 0, 0, 0], [1, 1, n, INDEX_HEAD_DIM])
                _write_entry_rows(exp, attn, b, e0, n, r_n, k_n, ratio=ratio, ent=ent, idx=idx)
                ttnn.deallocate(r_n)
                ttnn.deallocate(k_n)
            n_writes += 1
    return n_writes


# ---- the table -----------------------------------------------------------------------------------------------------------
def _chunk_addr(tensor, batch: int, row: int, n_banks: int, chunk_bytes: int) -> int:
    rows = int(tensor.shape[2])
    flat = (int(batch) * rows + int(row)) // TILE
    bank = flat % n_banks
    offset = int(tensor.buffer_address()) + (flat // n_banks) * int(chunk_bytes)
    return (bank << 32) | offset


def table_rows(exp: V41KvExport, cfg, *, slot: int, prompt_tokens: int | None = None):
    """Yield (group, layer, position, tensor, batch, row) for every chunk the contract asks of ``slot`` (device-free
    apart from the tensors' shapes): the logic the table and its tests share. ``prompt_tokens`` caps the entry rows (the
    table's extent is the export capacity by default)."""
    S = exp.max_seq_len if prompt_tokens is None else int(prompt_tokens)
    roles = _roles(cfg)
    for L in range(cfg.n_layers):
        r = roles[L]
        if not r.compress_ratio:
            for p in range(0, RING, TILE):
                yield "swa_window", L, p, exp.swa, exp.swa_batch(slot, L), p
            continue
        src = r.kv_source
        ent, idx = (exp.ent2, exp.idx2) if src in exp.sources2 else (exp.ent1, exp.idx1)
        n_rows = S // r.compress_ratio
        if cp2_split():
            # DS41F-0138: chip-major positions p' = c * half + local; the export tensors are chip-major too (row = c * S2 + local)
            half = split_half("csa_unified", r.compress_ratio, exp.max_seq_len)
            S2 = exp.max_seq_len // r.compress_ratio // 2
            for c in range(2):
                for p in range(0, RING // 2, TILE):
                    if L <= cfg.first_decoder_layer or exp.decoder:
                        yield "csa_unified", L, c * half + p, exp.win, exp.win_batch(slot, L), c * (RING // 2) + p
                    else:
                        yield "csa_unified", L, c * half + p, exp.zero, 0, p
                for w in range(0, n_rows // 2, TILE):
                    yield "csa_unified", L, c * half + RING // 2 + w, ent, exp.ent_batch(slot, src), c * S2 + w
                if r.index_source == L:
                    # one half per layer (the ring's kv_migration.split_half is per layer; the engine's ranges are per layer)
                    for w in range(0, n_rows // 2, TILE):
                        yield "index_k", L, c * half + w, idx, exp.ent_batch(slot, src), c * S2 + w
            continue
        for p in range(0, RING, TILE):
            if L <= cfg.first_decoder_layer or exp.decoder:
                yield "csa_unified", L, p, exp.win, exp.win_batch(slot, L), p
            else:  # the ring replays R >= 2541 tokens and rebuilds these windows itself
                yield "csa_unified", L, p, exp.zero, 0, p
        for w in range(0, n_rows, TILE):
            yield "csa_unified", L, RING + w, ent, exp.ent_batch(slot, src), w
        if r.index_source == L:
            for w in range(0, n_rows, TILE):
                yield "index_k", L, w, idx, exp.ent_batch(slot, src), w


def table_extents(exp: V41KvExport) -> dict:
    """Each config's max_sequence_length in the export's table. dnij port 12-03 (DS41F-0183): under CP2 chip 1's index keys sit
    at c * half + w with half = (RING + P) // 2 (P = the ring's positions, V41_EXPORT_CP2_POSITIONS), i.e. up to ~P + RING / 2:
    past max_seq_len when MAXSEQ == P (1,044,480 both; TT_FATAL "position 20480 >= max_sequence_length 20480 (config 2)" on
    host 34). Our deployed runner only fit because its MAXSEQ (1,048,576) > P. csa_unified already spans RING + max_seq_len;
    index_k takes the same extent under CP2."""
    return {
        "swa_window": RING,
        "csa_unified": RING + exp.max_seq_len,
        "index_k": (RING + exp.max_seq_len) if cp2_split() else exp.max_seq_len,
    }


def build_v41_kv_chunk_table(exp: V41KvExport, cfg, mesh_device, path: str) -> str:
    """The merged 3-config table, every chip of the mesh one device group (the exports are replicated), serialized to
    ``path`` (``serialize_prebuilt_kv_chunk_table``)."""
    from models.demos.common.prefill.runners.migration import get_num_dram_banks, serialize_prebuilt_kv_chunk_table

    D = ttnn.experimental.disaggregation
    extents = table_extents(exp)
    configs = []
    for g in GROUPS:
        c = D.KvChunkAddressTableConfig()
        c.num_layers = int(cfg.n_layers)
        c.max_sequence_length = int(extents[g])
        c.num_slots = int(exp.table_slots or exp.num_users)
        c.chunk_n_tokens = TILE
        c.chunk_size_bytes = int(CHUNK_BYTES[g])
        configs.append(c)
    # named like the ring's configs; the name-map constructor assigns ids in sorted key order = GROUPS order
    table = D.KvChunkAddressTable({config_name(g): c for g, c in zip(GROUPS, configs)})
    rows, cols = (int(v) for v in mesh_device.shape)
    fnids = [mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for r in range(rows) for c in range(cols)]
    groups = spread_device_groups(table, fnids, read_spread())
    host = table_host()
    for fid in fnids:
        table.set_fabric_node_host(fid, host_name=host)
    n_banks = int(get_num_dram_banks(mesh_device))
    n = 0
    # table slots past the physical ones alias physical slot 0 (only it is ever a migration source with PREFILL_V41_ALIAS_SLOTS)
    for slot in range(int(exp.table_slots or exp.num_users)):
        for g, L, pos, t, b, row in table_rows(exp, cfg, slot=slot if slot < exp.num_users else 0):
            loc = D.KvCacheLocation()
            loc.noc_addr = _chunk_addr(t, b, row, n_banks, CHUNK_BYTES[g])
            loc.size_bytes = int(CHUNK_BYTES[g])
            loc.device_group_index = groups[int(L) % len(groups)]
            table.set(int(L), int(pos), int(slot), loc, GROUPS.index(g))
            n += 1
    logger.info(
        f"[v41 kv export] table: {n} chunk locations over {len(GROUPS)} configs, {len(fnids)} chips, {n_banks} banks, "
        f"reads spread over {len(groups)} chip(s)"
    )
    return serialize_prebuilt_kv_chunk_table(table=table, path=path)


def read_spread() -> int:
    """tt-blaze DS41F-0154 (V41_EXPORT_READ_SPREAD, default 1): how many chips the KV Manager reads the export from. The KV
    Manager reads every chunk of a device group from the group's FIRST chip (tt-d-gen kv_chunk_index_builder.cpp, "the
    designated reader"), so with one group every migration leaves host 30 through chip (0, 0) -- trained to PCIe x1 there:
    720 GB over one x1 link at ~0.5 GB/s in 24 min of AgentX c20, the prefill galaxy's bottleneck. The export is replicated
    on every chip (the entries / keys / windows are SP-all-gathered before the write), so any chip can serve a read."""
    return max(1, int(os.environ.get("V41_EXPORT_READ_SPREAD", "1")))


def spread_device_groups(table, fnids, spread: int) -> list:
    """The device groups layer L reads from (group L % len). spread 1: ONE group of every chip (as before). spread > 1: ``spread``
    single-chip groups, chips k * (len / spread) of the mesh order, so neighbouring layers are read through different chips.
    Single chips because ``add_device_group`` sorts a group's chips and returns an existing identical group
    (kv_chunk_address_table.cpp): rotations of the full chip list all collapse into the one group whose first chip is
    (0, 0) -- measured 11-14 08:06, 100 % of d2h still on chip 0 with 32 rotated groups. A single-chip group lists only the
    replica it is read from; the KV Manager writes into the prefill galaxy only for decode-to-prefill pulls and the store,
    both off on this stack."""
    if int(spread) <= 1:
        return [table.add_device_group(list(fnids))]
    spread = min(int(spread), len(fnids))
    step = len(fnids) // spread
    return [table.add_device_group([fnids[k * step]]) for k in range(spread)]


def read_back(exp: V41KvExport, cfg, slot: int, prompt_tokens: int) -> dict:
    """The exported rows as the ring would read them (host, first chip): {layer: {swa_window|csa_unified|index_k:
    [rows, width]}}, positions in contract order -- the device-free check of the export against a cache snapshot."""
    host = {k: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float() for k, t in exp.tensors().items()}
    by_id = {id(t): k for k, t in exp.tensors().items()}
    out: dict = {}
    for g, L, pos, t, b, row in table_rows(exp, cfg, slot=slot, prompt_tokens=prompt_tokens):
        out.setdefault(L, {}).setdefault(g, []).append(host[by_id[id(t)]][b, 0, row : row + TILE])
    return {L: {g: torch.cat(v, dim=0) for g, v in d.items()} for L, d in out.items()}
