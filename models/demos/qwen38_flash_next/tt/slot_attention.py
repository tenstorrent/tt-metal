# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated attention + QSA of Qwen3.8-Flash-Next with one user per chip (tt/slots.py).

Chip (r, c) runs the whole attention block (24 query heads, both KV heads) for user c of mesh row r: the weights are
replicated over the row's columns (the qwen36 TPAttention code with the mesh's TP set to 1), every chip takes its
user's segment of the row's residual (mesh_partition over the columns) and the outputs are gathered back over the
row. Each chip owns its user's KV caches (fp8 by default, one [V | K] row cache per KV head) and QSA block cache.

Prefill: the new users go through their prompts chunk by chunk together, so a chunk has the same positions on every
chip; the chips whose user has no prompt left at the chunk (or is not new) skip every cache write. Decode: every chip
at its own position; cache rows are written at per-chip positions, cos / sin are per chip, and the QSA selection of
each chip uses its own visible blocks.

QSA decode keeps no raw token keys: the pooled key of the block in progress is accumulated per chip (the sum of its
keys so far, fp32) and written to the block cache when the block completes. A prefill leaves the sum of the prompt's
trailing partial block.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode, apply_partial_rope_prefill
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention
from models.demos.blackhole.qwen36.utils.substate import substate
from models.demos.qwen38_flash_next.tt.attention import AttentionOpsMixin, AttentionOpts
from models.demos.qwen38_flash_next.tt.matmul_configs import call_program_config, prefill_2d_config, qsa_score_configs
from models.demos.qwen38_flash_next.tt.ple_slots import row_slot_settle, row_slot_start, row_slot_write
from models.demos.qwen38_flash_next.tt.qsa_indexer import (
    COMPUTE_HIFI4,
    SENTINEL,
    IndexerConfig,
    Qwen38QSAIndexer,
    group_rows,
    head_sum_rows,
    score_groups,
    tail_rows,
)
from models.demos.qwen38_flash_next.tt.slots import SKIP, per_chip, per_chip_positions
from models.demos.qwen38_flash_next.tt.sparse_kv_cache import SparseKVCache


@dataclass
class PrefillChunk:
    """One prefill chunk of the new users: positions start .. start + length - 1 on every chip, the same for the
    whole model (built once per chunk, shared by the layers, freed after it)."""

    start: int
    length: int
    valid: torch.Tensor  # int [rows, cols]: how many of the chunk's tokens are the chip's prompt (0: no writes)
    ends: torch.Tensor  # bool [rows, cols]: the chip's prompt ends inside this chunk (after `valid` tokens)
    rows: object = None  # uint32 per chip: KV row position (start, or SKIP)
    blocks: object = None  # uint32 per chip: block cache row (start / ratio, or SKIP)
    tail: object = None  # bf16 [1, 1, 1, T_pad] per chip: 1 on the prompt's trailing partial block (ending chips)
    keep: object = None  # fp32 [1, 1, 1, 1] per chip: 0 where the prompt ends in this chunk, else 1

    @staticmethod
    def _values(start, length, valid, ends, ratio):
        valid = torch.as_tensor(valid, dtype=torch.long)
        ends = torch.as_tensor(ends, dtype=torch.bool)

        if valid.ndim != 2 or ends.shape != valid.shape:
            raise ValueError("valid and ends must have matching [rows, cols] shapes")
        if start < 0 or length <= 0 or ratio <= 0:
            raise ValueError("invalid prefill chunk parameters")
        if bool(((valid < 0) | (valid > length)).any()):
            raise ValueError("valid lengths outside chunk")
        if bool((ends & (valid == 0)).any()):
            raise ValueError("a prompt cannot end with zero valid tokens")

        writes = valid > 0
        skip = torch.full_like(valid, SKIP)

        rows = torch.where(writes, torch.full_like(valid, start), skip)
        blocks = torch.where(writes, torch.full_like(valid, start // ratio), skip)

        padded = -(-length // (ratio * ttnn.TILE_SIZE)) * ratio * ttnn.TILE_SIZE
        tail = torch.zeros(*valid.shape, 1, padded)

        for r, c in ends.nonzero().tolist():
            e = int(valid[r, c])
            tail[r, c, 0, (e // ratio) * ratio : e] = 1.0

        keep = (~ends).float()[:, :, None, None]
        return valid, ends, rows, blocks, tail, keep

    @classmethod
    def build(cls, mesh, start, length, valid, ends, ratio):
        """Allocate a new chunk; preserves the existing eager API."""
        valid, ends, rows, blocks, tail, keep = cls._values(start, length, valid, ends, ratio)

        chunk = cls(start, length, valid, ends)
        chunk.rows = per_chip_positions(mesh, rows)
        chunk.blocks = per_chip_positions(mesh, blocks)
        chunk.tail = per_chip(mesh, tail, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        chunk.keep = per_chip(mesh, keep, ttnn.float32, layout=ttnn.TILE_LAYOUT)
        return chunk

    def copy_from(self, source):
        """Validate all metadata tensors before copying into trace-owned buffers."""
        if self.length != source.length:
            raise ValueError("chunk length changed")
        if self.valid.shape != source.valid.shape:
            raise ValueError("chunk grid shape changed")
        pairs = []
        for name in ("rows", "blocks", "tail", "keep"):
            dst = getattr(self, name)
            src = getattr(source, name)
            if dst is None or src is None:
                raise RuntimeError(f"missing chunk tensor: {name}")
            if dst.shape != src.shape or dst.dtype != src.dtype or dst.layout != src.layout:
                raise ValueError(f"incompatible chunk tensor: {name}")
            pairs.append((src, dst))
        for src, dst in pairs:
            ttnn.copy(src, dst)
        self.start = source.start
        self.valid = source.valid.clone()
        self.ends = source.ends.clone()

    def update(self, mesh, start, valid, ends, ratio):
        """Update persistent device inputs outside trace capture.

        The chunk length and per-chip grid shape must remain unchanged.
        Existing device tensors retain their addresses.
        """
        valid, ends, rows, blocks, tail, keep = self._values(start, self.length, valid, ends, ratio)

        if valid.shape != self.valid.shape:
            raise ValueError("cannot change the persistent chunk grid shape")

        if any(t is None for t in (self.rows, self.blocks, self.tail, self.keep)):
            raise RuntimeError("cannot update a freed or uninitialized chunk")

        uploads = (
            (rows, self.rows, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            (blocks, self.blocks, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            (tail, self.tail, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (keep, self.keep, ttnn.float32, ttnn.TILE_LAYOUT),
        )

        for host, target, dtype, layout in uploads:
            if dtype == ttnn.uint32:
                temporary = per_chip_positions(mesh, host)
            else:
                temporary = per_chip(mesh, host, dtype, layout=layout)

            try:
                ttnn.copy(temporary, target)
            finally:
                ttnn.deallocate(temporary)

        self.start = int(start)
        self.valid = valid
        self.ends = ends
        return self

    def free(self):
        for name in ("rows", "blocks", "tail", "keep"):
            tensor = getattr(self, name)
            if tensor is not None:
                ttnn.deallocate(tensor)
                setattr(self, name, None)


def decode_width(n_blocks, block_topk, cache_rows):
    """Block columns a decode step scores when the longest visible prefix has n_blocks complete blocks: a power of two
    of at least block_topk (top-k takes block_topk of them) and n_blocks, within the cache. A traced decode keeps one
    trace per width, so the width only changes when a user's context doubles."""
    width = max(block_topk, ttnn.TILE_SIZE)
    while width < n_blocks:
        width *= 2
    return min(width, cache_rows)


class QSADecodeInputs:
    """Per-step inputs of SlotQSAIndexer.decode_static, built on the host from the slot positions and the same for
    every attention layer of the model. Eager decode builds one per step; a traced decode keeps one and writes the
    next step's values into its tensors before each replay (write), so the trace keeps reading them where it was
    captured. width: block columns scored (decode_width)."""

    def __init__(self, width):
        self.width = width
        self.tensors = {}

    def __getattr__(self, name):
        tensors = self.__dict__.get("tensors", {})
        if name in tensors:
            return tensors[name]
        raise AttributeError(name)

    def write(self, mesh, values):
        """values: {name: (host [rows, cols, *shape], dtype, layout)} -> the device tensors, in place when present."""
        for name, (host, dtype, layout) in values.items():
            t = per_chip(mesh, host, dtype, layout=layout)
            if name in self.tensors:
                ttnn.copy(t, self.tensors[name])
                ttnn.deallocate(t)
            else:
                self.tensors[name] = t

    def free(self):
        for t in self.tensors.values():
            ttnn.deallocate(t)
        self.tensors = {}


class VerifyAttentionRows:
    """The attention inputs of a verify pass with its n = k + 1 inputs per user as n rows (P4, QWEN38_SPEC_GDN_SCAN),
    built once per pass from the n input sets' decode inputs and shared by the model's attention layers
    (verify_attention_rows): every per-input tensor of a decode step, its n inputs' side by side as rows.

    n; cos / sin: the attention RoPE rows [1, n, 1, rope_dim] (apply_partial_rope_decode with B = n); kv_rows: the KV row
    of input 0 (uint32 per chip, SKIP when the chip's user takes no input: update_padded_kv_cache writes all n rows from
    there or none); qsa: QSADecodeInputs whose q_cos / q_sin / store_cos / store_sin [1, 1, n, rope_dim], query / hold
    [1, 1, n, 1], dense / mask / inv TILE and tail ROW_MAJOR [1, 1, n, width] hold n rows (width: the widest input's
    block columns); keeps / store_indices: the n inputs' keep [1, 1, 1, 1] and store_index tensors as they are;
    store_rows: the n store indices as one int32 ROW_MAJOR [n] (one page: paged_update_cache's update_idxs for the
    n block rows in one write, SlotQSAIndexer._store_blocks), None at n = 1 (the decode's write); start_masks: the 0 / 1
    slot masks of the block sum's start select (ple_slots.slot_masks of GdnSlotSelection.own_sel), made once per pass
    for every attention layer (they depend on the selection only), None: each layer makes its own."""

    def __init__(self, n, cos, sin, kv_rows, qsa, keeps, store_indices, store_rows=None, start_masks=None):
        self.n, self.cos, self.sin, self.kv_rows = n, cos, sin, kv_rows
        self.qsa, self.keeps, self.store_indices = qsa, keeps, store_indices
        self.store_rows = store_rows
        self.start_masks = start_masks


# Rows past max_seq_len in each slot KV cache: a verify pass writes its n <= one tile row of inputs' rows from input 0's
# position (forward_verify_rows), so a user whose only real input sits at the last positions still writes inside the
# buffer. No query reads them (verify_attention_rows).
VERIFY_KV_HEADROOM = ttnn.TILE_SIZE

# The decode inputs a verify pass's attention takes as n rows, and the dim they stack on.
VERIFY_ROW_FIELDS = ("q_cos", "q_sin", "store_cos", "store_sin", "query", "hold", "dense", "mask", "inv", "tail")


def verify_attention_rows(steps, owned, max_seq_len):
    """A verify pass's decode inputs (steps: its n SlotPass("decode"), each with cos, sin, rows, qsa, positions,
    active) -> VerifyAttentionRows: one concat per field (owned: the new tensors, the caller frees them after the pass).

    Stale rows: the KV write takes all n rows of a user from its input 0's row, so a user with fewer drafts than k writes
    rows past its last real input too, and every pass writes rows past what the host will accept. Every such row is
    rewritten before any query reads it: a later query of the same pass at position q reads rows <= q only (its index
    row), and the next pass starts at the user's next position and writes its rows first. Asserted here: every real
    input is inside max_seq_len, and the written rows (stale ones too) inside the buffer, max_seq_len +
    VERIFY_KV_HEADROOM rows (the device does not check). So a user near the end of its context verifies with fewer
    drafts (the generator caps them by the positions left), down to its last token alone."""
    n = len(steps)
    first = steps[0]
    taking = torch.as_tensor(first.active, dtype=torch.bool)
    if taking.any():
        last_real = max(
            int(torch.as_tensor(s.positions)[torch.as_tensor(s.active, dtype=torch.bool)].max())
            for s in steps
            if torch.as_tensor(s.active, dtype=torch.bool).any()
        )
        assert last_real < max_seq_len, f"a verify input at position {last_real}: past max_seq_len {max_seq_len}"
        last_row = int(torch.as_tensor(first.positions)[taking].max()) + n - 1
        capacity = max_seq_len + VERIFY_KV_HEADROOM
        assert last_row < capacity, f"verify rows up to {last_row} outside the KV cache ({capacity} rows)"

    def stacked(parts, dim):
        if len(parts) == 1:
            return parts[0]
        out = ttnn.concat(parts, dim=dim)
        owned.append(out)
        return out

    qsas = [step.qsa for step in steps]
    qsa = QSADecodeInputs(max(q.width for q in qsas))
    for name in VERIFY_ROW_FIELDS:
        qsa.tensors[name] = stacked([getattr(q, name) for q in qsas], dim=2)
    store_indices = [q.store_index for q in qsas]
    return VerifyAttentionRows(
        n,
        stacked([step.cos for step in steps], dim=1),
        stacked([step.sin for step in steps], dim=1),
        first.rows,
        qsa,
        [q.keep for q in qsas],
        store_indices,
        store_rows=None if n == 1 else verify_store_rows(store_indices, owned),
    )


def verify_store_rows(store_indices, owned):
    """The n inputs' store indices (int32 ROW_MAJOR [1, 1, 1, 1] each, -1: no block completes) -> int32 ROW_MAJOR [n]
    in input order: paged_update_cache reads its update_idxs as one page, so the [1, 1, n, 1] stack (one page per row;
    a last-dim concat of 4-byte rows is refused as unaligned) is reshaped to one row. New tensors go into owned."""
    n = len(store_indices)
    stack = ttnn.concat(store_indices, dim=2)  # [1, 1, n, 1]
    owned.append(stack)
    rows = ttnn.reshape(stack, (n,))
    if not _shares_buffer(rows, stack):  # a page-size change is a copy on the device
        owned.append(rows)
    return rows


def rows_to_dim0(x):
    """[1, 1, n, D] TILE (n rows in one tile) -> [n, 1, 1, D] TILE (one tile each): untilize, reshape (a view of the
    row-major rows), tilize. The same values."""
    n, D = x.shape[-2], x.shape[-1]
    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.to_layout(ttnn.reshape(rm, (n, 1, 1, D)), ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm)
    return out


def rows_to_dim2(x):
    """rows_to_dim0's inverse: [n, 1, 1, D] TILE -> [1, 1, n, D] TILE."""
    n, D = x.shape[0], x.shape[-1]
    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.to_layout(ttnn.reshape(rm, (1, 1, n, D)), ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm)
    return out


def _shares_buffer(a, b):
    """Whether a is a view of b's buffer (freed with b); a tensor without buffer addresses (the host stand-in) is."""
    address = getattr(a, "buffer_address", None)
    return address is None or address() == b.buffer_address()


class SlotQSAIndexer(Qwen38QSAIndexer):
    """The QSA indexer of one attention layer with one user per chip. Keeps only the pooled block cache and the
    per-chip sum of the block in progress (no raw token keys); positions come from the caller (tt/slots.py)."""

    def reset_state(self, max_seq_len):
        super().reset_state(max_seq_len)
        ttnn.deallocate(self._key_cache)  # decode pools from the running block sum instead
        self._key_cache = None
        self._acc = ttnn.zeros(
            (1, 1, 1, self.cfg.head_dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._chunk = None
        # The last token of every block the cache holds, uploaded once: decode slices it, never reallocates it.
        self._block_last_tokens(self._block_cache.shape[-2])
        # The fast block scores' head-sum rows, one per query count n (decode 1, a verify pass k + 1) whose stacked
        # heads fit one tile row; uploaded here, before any trace capture, like the last-token row.
        if getattr(self, "_head_rows", None) is None:
            self._head_rows = {n: self._put_head_rows(n) for n in range(1, ttnn.TILE_SIZE // self.cfg.n_heads + 1)}
        self._score_plans = {}

    # -------------------------------------------------------------------------------------------- prefill
    # No device constant made by a prefill outlives the call: a prefill runs between decode trace replays, and a
    # tensor allocated after a capture may sit where the trace keeps its temporaries (a replay overwrites it). The
    # block-key RoPE rows and the tail rows are therefore built per call instead of kept in the base class's caches.
    def _prepare_sparse_trace_constants(self, start, length):
        """Allocate sparse QSA constants outside trace capture."""
        c = self.cfg
        end = start + length

        if end // c.compress_ratio <= c.block_topk:
            return {}, {}

        align = c.compress_ratio * ttnn.TILE_SIZE
        padded = -(-length // align) * align
        first = max(start, c.dense_rows)
        n_blocks = self._prefill_blocks(start, padded)
        rows = group_rows(c.n_heads, n_blocks)

        queries = {}
        tails = {}

        try:
            for _, _, lo, hi in score_groups(start, first, end, padded, rows):
                queries[(lo, hi)] = self._put_float(torch.arange(lo, hi), (1, 1, -1, 1))

            tails[(first, end)] = self._put_indices(
                tail_rows(
                    first,
                    end,
                    c.compress_ratio,
                    c.index_width - c.budget,
                )
            )
        except BaseException:
            for tensor in (*queries.values(), *tails.values()):
                ttnn.deallocate(tensor)
            raise

        return queries, tails

    def _prefill_query_positions(self, lo, hi, *, start=None, end=None):
        """Borrow constants only from the matching prefill shape."""
        if start is not None and end is not None:
            offset = self._rope_offset
            key = (
                start + offset,
                end + offset,
                self.cfg.compress_ratio,
            )
            prepared = getattr(self, "_prepared_trace_sparse", {})
            if key in prepared:
                queries, _ = prepared[key]
                if (lo, hi) not in queries:
                    raise RuntimeError(f"Missing prepared QSA query range {(lo, hi)} " f"for prefill shape {key}")
                return queries[(lo, hi)], True

        return super()._prefill_query_positions(lo, hi, start=start, end=end)

    def prepare_trace_block_rope(self, start, length):
        """Upload block-key RoPE before TTNN trace capture.

        The prepared tensors remain live until release_trace_block_rope().
        Normal eager prefill continues using per-call tensors.
        """
        ratio = self.cfg.compress_ratio
        positions = range(
            start + self._rope_offset,
            start + length + self._rope_offset,
            ratio,
        )
        key = (positions.start, positions.stop, positions.step)

        prepared = getattr(self, "_prepared_trace_rope", None)
        if prepared is None:
            prepared = {}
            self._prepared_trace_rope = prepared

        refs = getattr(self, "_prepared_trace_rope_refs", None)
        if refs is None:
            refs = {}
            self._prepared_trace_rope_refs = refs

        if key not in prepared:
            import torch

            prepared[key] = self.cfg.rope.rows(
                self.mesh,
                torch.arange(
                    positions.start,
                    positions.stop,
                    positions.step,
                ),
            )

        sparse = getattr(self, "_prepared_trace_sparse", None)
        if sparse is None:
            sparse = {}
            self._prepared_trace_sparse = sparse

        if key not in sparse:
            try:
                sparse[key] = self._prepare_sparse_trace_constants(start, length)
            except BaseException:
                if refs.get(key, 0) == 0:
                    cos, sin = prepared.pop(key)
                    ttnn.deallocate(cos)
                    ttnn.deallocate(sin)
                raise

        refs[key] = refs.get(key, 0) + 1
        return key

    def release_trace_block_rope(self, key=None):
        """Release prepared RoPE after the referencing trace is gone.

        When key is supplied, retain tensors owned by other trace entries.
        The no-argument form preserves the existing full-cleanup behavior.
        """
        prepared = getattr(self, "_prepared_trace_rope", {})
        refs = getattr(self, "_prepared_trace_rope_refs", {})

        if key is None:
            if any(refs.get(item, 0) > 0 for item in prepared):
                raise RuntimeError("Cannot release prepared RoPE while traces still own it")
            keys = list(prepared)
        else:
            keys = [key] if key in prepared else []

        for item in keys:
            if key is not None:
                count = refs.get(item, 0)
                if count > 1:
                    refs[item] = count - 1
                    continue
                if count == 1:
                    refs.pop(item, None)

            cos, sin = prepared[item]
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
            del prepared[item]
            refs.pop(item, None)

            queries, tails = getattr(self, "_prepared_trace_sparse", {}).pop(item, ({}, {}))

            for tensor in (*queries.values(), *tails.values()):
                ttnn.deallocate(tensor)

    def _block_keys(self, k, start=0, cache_rope=True, rope=None):
        return super()._block_keys(k, start=start, cache_rope=False, rope=rope)

    def _prefill_tails(self, t0, t1):
        """Tail index rows of the queries t0 .. t1 - 1, uploaded for this call (_sparse_indices frees them)."""
        for _, tails in getattr(self, "_prepared_trace_sparse", {}).values():
            tensor = tails.get((t0, t1))
            if tensor is not None:
                return tensor

        c = self.cfg
        return self._put_indices(tail_rows(t0, t1, c.compress_ratio, c.index_width - c.budget))

    def _sparse_indices(self, block_tokens, tails):
        out = super()._sparse_indices(block_tokens, tails)

        borrowed = any(
            tails is tensor
            for _, prepared in getattr(self, "_prepared_trace_sparse", {}).values()
            for tensor in prepared.values()
        )

        if not borrowed:
            ttnn.deallocate(tails)

        return out

    def _prefill_blocks(self, start, padded):
        """A later chunk (start > 0) scores the cached blocks up to the decode width that holds its end (a power of
        two, slot_attention.decode_width) instead of exactly up to its end, so that the chunks of every prompt (and the
        sparse steps of a row-split prefill) run one program variant per power of two rather than one per start: all of
        them are compiled before the decode traces are captured (Qwen38FlashNextModel.warm_up_prefill). The blocks past
        the chunk's end are never candidates (_sparse_block_tokens and _split_block_tokens mask every block that ends
        after the query), so the selection does not change."""
        n = (start + padded) // self.cfg.compress_ratio
        if not start:
            return n
        rows = self._block_cache.shape[-2]
        assert n <= rows, f"prefill chunk to block {n}, the cache holds {rows}"
        return decode_width(n, self.cfg.block_topk, rows)

    def prefill_shape(self, start, T):
        """Warm key (Qwen38FlashNextModel.ensure_warm) of a prefill chunk of T tokens from start: every Python branch of
        prefill that picks different ops or shapes depends on these values only."""
        c = self.cfg
        end = start + T
        if end // c.compress_ratio <= c.block_topk:  # dense: the index rows start .. end - 1 of the dense table
            return ("qsa_dense", start, T)
        align = c.compress_ratio * ttnn.TILE_SIZE
        padded = -(-T // align) * align
        # Queries below dense_rows keep every token (start < first): their rows come from the dense table.
        first = max(start, c.dense_rows)
        return ("qsa_sparse", T, start == 0, self._prefill_blocks(start, padded), first - start)

    def prefill(self, x, cos, sin, chunk: PrefillChunk):
        """x [1, 1, T, H] (each chip its user's chunk), cos / sin at the chunk's positions -> index rows
        uint32 [1, 1, T, index_width] (the same positions on every chip; rows past a chip's prompt are unused)."""
        c = self.cfg
        T = x.shape[-2]
        end = chunk.start + T
        assert self._block_cache is not None, "SlotQSAIndexer.prefill needs reset_state"
        assert chunk.start % (c.compress_ratio * ttnn.TILE_SIZE) == 0, f"chunk start {chunk.start}"
        sparse = end // c.compress_ratio > c.block_topk
        align = c.compress_ratio * ttnn.TILE_SIZE
        T_pad = -(-T // align) * align
        if T_pad != T:
            x, cos, sin = (ttnn.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0)), value=0.0) for t in (x, cos, sin))
        self._chunk = chunk
        try:
            return self._forward_aligned(x, cos, sin, chunk.start, T, sparse)
        finally:
            self._chunk = None

    def _write_prefill_caches(self, k, block_k, start, end, runtime_key_positions=None, runtime_block_positions=None):
        """Block keys at start / ratio on the chips that take part in the chunk; the prompt's trailing partial block
        into the running sum of the chips whose prompt ends here (the others keep theirs). The runtime positions of
        the traced one-user-per-row prefill (Qwen38QSAIndexer) do not apply: the chunk's positions are per chip."""
        if runtime_key_positions is not None or runtime_block_positions is not None:
            raise ValueError("one user per chip writes the indexer caches at the chunk's per-chip positions")
        chunk = self._chunk
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self._block_cache, block_k, self._zero_slot(), chunk.blocks, 0, 1, 0, direct_offset=True
        )
        tail = ttnn.matmul(chunk.tail, k, dtype=ttnn.float32, compute_kernel_config=COMPUTE_HIFI4)  # [1, 1, 1, D]
        kept = ttnn.multiply(self._acc, chunk.keep)
        acc = ttnn.add(kept, tail)
        ttnn.copy(acc, self._acc)  # in place: a captured decode trace reads the sum there
        for t in (kept, tail, acc):
            ttnn.deallocate(t)

    def _split_write_caches(self, k_all, block_k, step):
        """Row-split prefill (Qwen38QSAIndexer.forward_prefill_split): the step's pooled block keys into every chip's
        block cache (no token key cache here). On the last step, the running sum of the prompt's trailing partial block
        (the raw token keys from block start n // ratio * ratio to n - 1; zero when n ends a block), which decode then
        continues. Every chip gets the same: the caller makes sure no other slot is in use."""
        c = self.cfg
        n_blocks = step.plan.end // c.compress_ratio
        assert n_blocks <= self._block_cache.shape[-2], f"prefill to {step.plan.end} tokens exceeds the block cache"
        # At a device position (as the KV rows): the program and a trace of it do not depend on where the step starts.
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self._block_cache,
            block_k,
            self._zero_slot(),
            step.block_start_positions(c.compress_ratio),
            0,
            1,
            0,
            direct_offset=True,
        )
        if not step.is_last:
            return
        width = k_all.shape[-2]

        def tail_mask(s):  # the same on every row (a step input: the last step's ops do not depend on n)
            first = s.n // c.compress_ratio * c.compress_ratio
            tail = torch.zeros(s.rows, 1, 1, width)
            tail[..., first - s.start : s.n - s.start] = 1.0
            return tail

        tail_t = step.input(("qsa_split_tail_mask", width), tail_mask, ttnn.bfloat16)
        acc = ttnn.matmul(tail_t, k_all, dtype=ttnn.float32, compute_kernel_config=COMPUTE_HIFI4)  # [1, 1, 1, D]
        ttnn.copy(acc, self._acc)  # in place: a captured decode trace reads the sum there
        ttnn.deallocate(acc)

    def _zero_slot(self):
        if getattr(self, "_slot", None) is None:
            self._slot = ttnn.zeros(
                (1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._slot

    # -------------------------------------------------------------------------------------------- decode
    def decode(self, x, positions, active):
        """One token per chip. x [1, 1, 1, H] (the chip's user's token), positions int [rows, cols] (each chip's
        position; anything for inactive chips), active bool [rows, cols] -> index rows uint32 [1, 1, 1, width]
        over each chip's own cache positions. Inactive chips write nothing and get a valid one-token row.
        Builds the step's inputs (decode_inputs) and runs decode_static."""
        inputs = self.decode_inputs(positions, active)
        try:
            return self.decode_static(x, inputs)
        finally:
            inputs.free()

    # The step's QSA inputs, packed per chip (slots.DecodePack): name -> values per chip.
    DECODE_SCALARS = ("keep", "hold", "store_index", "query")

    def decode_field_widths(self):
        """{name: values per chip} of decode_fields."""
        c = self.cfg
        widths = {name: 1 for name in self.DECODE_SCALARS}
        widths.update(dense=c.index_width, tail=c.index_width - c.budget, mask=c.index_width, inv=c.index_width)
        widths.update(q_pos=1, store_pos=1)
        return widths

    def decode_fields(self, positions, active):
        """The host part of a decode step: positions / active as in decode -> {name: [rows, cols, width]} per chip:
        keep, hold fp32; query int (the position); store_index int (-1: no block completes); dense, tail, mask, inv index rows
        (int, SENTINEL = masked); q_pos / store_pos: the RoPE table rows of the query and of the completing block's
        start (the device looks them up, Qwen38FlashNextModel.decode_slots_device). Vectorized over the chips."""
        c = self.cfg
        r = c.compress_ratio
        positions = torch.as_tensor(positions)
        active = torch.as_tensor(active, dtype=torch.bool)
        p = torch.where(active, positions, torch.zeros_like(positions)).to(torch.int64)
        n = (p + 1) // r  # complete blocks each chip sees
        idx_w = c.index_width
        assert c.dense_rows <= idx_w, f"dense rows {c.dense_rows} wider than the index rows {idx_w}"
        # causal_rows(t, t + 1, idx_w)[0]: the chip's own row t = p while p keeps every token, else row 0 (any valid
        # row: that chip takes its sparse row).
        own = torch.where(p < c.dense_rows, p, torch.zeros_like(p))[..., None]
        j = torch.arange(idx_w)
        dense = torch.where(j <= own, j, SENTINEL)
        # tail_rows(p, p + 1, r, idx_w - budget): the partial block p // r * r .. p.
        tok = ((p + 1) // r * r)[..., None] + torch.arange(idx_w - c.budget)
        tails = torch.where(tok <= p[..., None], tok, SENTINEL)
        use_sparse = (active & (n > c.block_topk))[..., None].expand(-1, -1, idx_w)
        completes = active & ((p + 1) % r == 0)
        sentinel = torch.full(use_sparse.shape, SENTINEL, dtype=torch.int64)
        zero = torch.zeros_like(sentinel)
        return {
            # 0 at a block start (a new sum); 1 on an inactive chip too: decode restores its sum anyway (hold), and the
            # verify rows' block-sum chain (verify_rows_projected) then passes it through without a hold of its own.
            "keep": ((p % r != 0) | ~active).float()[..., None],
            "hold": active.float()[..., None],
            "store_index": torch.where(completes, p // r, torch.full_like(p, -1))[..., None],
            "query": p[..., None],  # an integer field: the device typecasts it (a float bitcast keeps 19 bits)
            "dense": dense,
            "tail": tails,
            "mask": torch.where(use_sparse, sentinel, zero),
            "inv": torch.where(use_sparse, zero, sentinel),
            "q_pos": (p.clamp(min=0) + self._rope_offset)[..., None],
            "store_pos": ((p + 1 - r).clamp(min=0) + self._rope_offset)[..., None],
        }

    def decode_width_of(self, positions, active):
        """decode_width of the longest active prefix (0 active chips: the narrowest)."""
        c = self.cfg
        active = torch.as_tensor(active, dtype=torch.bool)
        p = torch.where(active, torch.as_tensor(positions), 0)
        n = (p + 1) // c.compress_ratio
        return decode_width(int(n[active].max()) if active.any() else 0, c.block_topk, self._block_cache.shape[-2])

    def decode_projected(self, q_raw, k, positions, active, qsa=None):
        """decode_static_projected with the step's inputs `qsa` (QSADecodeInputs), or built here from positions /
        active (decode_inputs) and freed after."""
        if qsa is not None:
            return self.decode_static_projected(q_raw, k, qsa)
        inputs = self.decode_inputs(positions, active)
        try:
            return self.decode_static_projected(q_raw, k, inputs)
        finally:
            inputs.free()

    def decode_inputs(self, positions, active, inputs=None, width=None):
        """The inputs of decode (one attention layer on its own; the model packs decode_fields instead): positions /
        active as above -> QSADecodeInputs (written into `inputs` when given). width: the block columns to score
        (default decode_width of the longest active prefix)."""
        if width is None:
            width = self.decode_width_of(positions, active)
        f = self.decode_fields(positions, active)
        rows, cols = f["keep"].shape[:2]
        F32, BF16, U32 = ttnn.float32, ttnn.bfloat16, ttnn.uint32
        TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

        def rope(at):
            cos, sin = self.cfg.rope.host(at.flatten())
            return (t.reshape(rows, cols, 1, cos.shape[-1]) for t in (cos, sin))

        q_cos, q_sin = rope(f["q_pos"])
        s_cos, s_sin = rope(f["store_pos"])

        def index(name):
            return f[name].to(torch.int32)[:, :, None]

        values = {
            "keep": (f["keep"][..., None], F32, TILE),
            "hold": (f["hold"][..., None], F32, TILE),
            "store_index": (f["store_index"].to(torch.int32), ttnn.int32, RM),
            "store_cos": (s_cos, BF16, TILE),
            "store_sin": (s_sin, BF16, TILE),
            "q_cos": (q_cos, BF16, TILE),
            "q_sin": (q_sin, BF16, TILE),
            "query": (f["query"].float()[..., None], F32, TILE),
            "dense": (index("dense"), U32, TILE),
            "tail": (index("tail"), U32, RM),
            "mask": (index("mask"), U32, TILE),
            "inv": (index("inv"), U32, TILE),
        }
        if inputs is None:
            inputs = QSADecodeInputs(width)
        assert inputs.width == width, f"decode inputs of width {inputs.width}, step needs {width}"
        inputs.write(self.mesh, values)
        return inputs

    def decode_static(self, x, inputs: QSADecodeInputs):
        """decode with the step's inputs on device: the same ops every step (a decode trace can capture them). Every
        chip scores inputs.width block columns and every step stores a block (index -1 on the chips whose block does
        not complete); each chip then takes its sparse row or its dense one (inputs.mask / inv)."""
        q_raw, k = self._project(x)
        return self.decode_static_projected(q_raw, k, inputs)

    def decode_static_projected(self, q_raw, k, inputs: QSADecodeInputs):
        """decode_static after its projection (_project of the token): q_raw [1, n_heads, 1, head_dim] and k
        [1, 1, 1, head_dim], both consumed. A verify pass projects all its inputs' rows in one call and runs this per
        input (Qwen38SlotAttention.forward_verify_rows)."""
        # Running block sum: a token at a block start (keep = 0) starts a new sum.
        k32 = ttnn.typecast(k, ttnn.float32)
        ttnn.deallocate(k)
        kept = ttnn.multiply(self._acc, inputs.keep)
        acc = ttnn.add(kept, k32)
        ttnn.deallocate(kept)
        ttnn.deallocate(k32)
        self._store_blocks(acc, inputs.store_cos, inputs.store_sin, [inputs.store_index])
        # Inactive chips keep their sum (a paused user's block in progress must survive). In place: trace addresses.
        hold = inputs.hold
        new = ttnn.multiply(acc, hold)
        old = ttnn.multiply(self._acc, ttnn.rsub(hold, 1.0))
        held = ttnn.add(new, old)
        ttnn.copy(held, self._acc)
        for t in (new, old, held, acc):
            ttnn.deallocate(t)
        return self._index_rows(q_raw, inputs)

    # ------------------------------------------------- verify pass over all n rows (P4, QWEN38_SPEC_GDN_SCAN)
    # The running block sum of a verify pass in prefix slots (the GDN / PLE rule, tt/gdn_slots.py): after the pass the
    # live sum (_acc, slot 0) holds the sum after input 0 and _acc_ahead [k, 1, 1, head_dim] fp32 the sums after inputs
    # 1 .. k (slots on dim 0: tile-native slices); the next pass (and the settle) starts from slot sel = the user's kept
    # inputs - 1 (GdnSlotSelection.own_sel), selected exactly (x * 1 + y * 0, tt/ple_slots.py row_slot_start). So the block sum needs
    # no snapshot and no commit. Decode, prefill and the MTP chain read _acc: the model settles first (settle_slots).

    @property
    def prefix_ready(self):
        """Whether verify passes keep the block sum in prefix slots (enable_prefix_slots ran)."""
        return getattr(self, "_acc_ahead", None) is not None

    def enable_prefix_slots(self, selection, ahead_blocks):
        """The ahead sums of ahead_blocks inputs (zeros; grown only before any trace exists, the model checks) and the
        model's slot selection (shared with the GDN and PLE layers)."""
        self._selection = selection
        if self.prefix_ready and self._acc_ahead.shape[0] >= ahead_blocks:
            return
        if self.prefix_ready:
            ttnn.deallocate(self._acc_ahead)
        self._acc_ahead = ttnn.zeros(
            (ahead_blocks, 1, 1, self.cfg.head_dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def prefix_slot_bytes(self):
        """Device bytes of the ahead sums per chip (logical; 0 without)."""
        return 0 if not self.prefix_ready else self._acc_ahead.shape[0] * self.cfg.head_dim * 4

    def _start_sum(self, masks=None):
        """The chip's user's sum at its slot (a new tensor; at sel = 0 the live sum's values). masks: the pass's slot
        masks of own_sel (VerifyAttentionRows.start_masks), or None (made here)."""
        sel = self._selection
        return row_slot_start(ttnn, self._acc, self._acc_ahead, sel.own_sel, sel.slots, masks=masks)

    def settle_slots(self):
        """The chip's user's sum from its selected slot into the live sum (the model writes sel = 0 afterwards)."""
        if self.prefix_ready and getattr(self, "_acc", None) is not None:
            sel = self._selection
            row_slot_settle(ttnn, self._acc, self._acc_ahead, sel.own_sel, sel.slots)

    def verify_rows_projected(self, q_raw, k, rows):
        """The indexer of a verify pass over its n inputs at once (P4): q_raw [1, n_heads, n, head_dim], k [1, 1, n,
        head_dim] (_project of the chip's user's n rows, both consumed), rows: VerifyAttentionRows -> index rows uint32
        [1, 1, n, index_width] (row t: input t's, as decode_static_projected of input t after inputs 0 .. t - 1).

        Block sum: s_t = s_{t-1} * keep_t + k_t from the start slot, op for op the decode's update, unrolled over the n
        rows (an input the chip does not take has keep 1 and its key zeroed by hold, so s passes through unchanged:
        x * 1 + 0, decode's hold). Store: every block the pass closes is written before any row is scored, so a block
        closed by input t is in the cache for the queries of inputs t .. n - 1, and the earlier ones do not see it
        (its last token is past their position: _index_rows). Then the sums after inputs 0 .. n - 1 go into the slots.
        """
        n = k.shape[-2]
        qsa = rows.qsa
        D = k.shape[-1]
        start = self._start_sum(getattr(rows, "start_masks", None))
        k32 = ttnn.typecast(k, ttnn.float32)
        ttnn.deallocate(k)
        k_taken = ttnn.multiply(k32, qsa.hold)  # [1, 1, n, D] x [1, 1, n, 1]: zero where the chip takes no input
        ttnn.deallocate(k32)
        # The n key rows on dim 0 ([n, 1, 1, D], one tile each): row t is then a tile-native slice. On dim 2 they share
        # one tile, and ttnn cuts a row at a non-tile offset row-major (untilize, slice, tilize) every time.
        k_rows = k_taken if n == 1 else rows_to_dim0(k_taken)
        if k_rows is not k_taken:
            ttnn.deallocate(k_taken)
        sums, s = [start], start
        for t in range(n):
            k_t = k_rows if n == 1 else ttnn.slice(k_rows, (t, 0, 0, 0), (t + 1, 1, 1, D))
            kept = ttnn.multiply(s, rows.keeps[t])
            s = ttnn.add(kept, k_t)
            ttnn.deallocate(kept)
            if k_t is not k_rows:
                ttnn.deallocate(k_t)
            sums.append(s)
        ttnn.deallocate(k_rows)
        # The sum after each input: stacked on dim 0 (tile-native concat) for the slots, on dim 2 for the block store.
        stacked = None if n == 1 else ttnn.concat(sums[1:], dim=0)  # [n, 1, 1, D]
        after = sums[1] if n == 1 else rows_to_dim2(stacked)  # [1, 1, n, D]
        self._store_blocks(after, qsa.store_cos, qsa.store_sin, rows.store_indices, rows.store_rows)
        if after is not sums[1]:
            ttnn.deallocate(after)
        row_slot_write(ttnn, sums[1:], self._acc, self._acc_ahead, stacked=stacked)
        if stacked is not None:
            ttnn.deallocate(stacked)
        for t in sums:  # the start sum and the sums after each input
            ttnn.deallocate(t)
        return self._index_rows(q_raw, qsa)

    def _index_rows(self, q_raw, inputs):
        """The index rows of n queries of the chip's user (decode: one; a verify pass: its n inputs, P4): q_raw
        [1, n_heads, n, head_dim] (consumed), inputs with n rows of q_cos / q_sin / query / dense / tail / mask / inv
        (QSADecodeInputs, or VerifyAttentionRows.qsa) -> uint32 ROW_MAJOR [1, 1, n, index_width]. Every block the n
        queries may select is in the block cache already (the callers store first); query i sees only the blocks whose
        last token is at or before its own position (inputs.query)."""
        c = self.cfg
        width = inputs.width
        # width >= every active user's complete blocks (decode_width), and a user drops blocks only with more than
        # block_topk of them: at width <= block_topk every row is dense, so the scores and the top-k are skipped.
        if width <= c.block_topk:
            ttnn.deallocate(q_raw)
            return ttnn.to_layout(inputs.dense, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        candidates = self._candidates(q_raw, inputs)  # bf16 ROW_MAJOR [1, 1, n, width]
        tokens = self._topk_tokens(candidates)  # [1, 1, n, budget]
        ttnn.deallocate(candidates)
        sparse_row = ttnn.concat([tokens, inputs.tail], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        sparse_t = ttnn.to_layout(sparse_row, ttnn.TILE_LAYOUT)
        ttnn.deallocate(sparse_row)
        a = ttnn.bitwise_and(sparse_t, inputs.mask)
        b = ttnn.bitwise_and(inputs.dense, inputs.inv)
        out_t = ttnn.bitwise_or(a, b)
        for t in (sparse_t, a, b):
            ttnn.deallocate(t)
        out = ttnn.to_layout(out_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out_t)
        return out

    def _candidates(self, q_raw, inputs):
        """The top-k input of _index_rows: q_raw [1, n_heads, n, head_dim] (consumed) -> bf16 ROW_MAJOR [1, 1, n,
        width], query i's block scores over the first inputs.width cache blocks, -inf on the blocks past its position
        (whose last token is after inputs.query). The scores come from _fast_block_scores when a plan fits
        (_score_plan), else from the stacked _block_scores; the mask, the bf16 cast and the layout are the same."""
        c = self.cfg
        width = inputs.width
        q = self._queries(q_raw, inputs.q_cos, inputs.q_sin)
        ttnn.deallocate(q_raw)
        # A slice over a whole tensor returns that tensor itself: free only a part, never the cache or the table.
        blocks = ttnn.slice(self._block_cache, (0, 0, 0, 0), (1, 1, width, c.head_dim))
        plan = self._score_plan(q.shape[-2], width)
        scores = self._block_scores(q, blocks) if plan is None else self._fast_block_scores(q, blocks, plan)
        ttnn.deallocate(q)
        if blocks is not self._block_cache and width < self._block_cache.shape[-2]:
            ttnn.deallocate(blocks)
        # Blocks past a query's position: the last-token row [1, 1, 1, width] against the query column [1, 1, n, 1],
        # broadcast both ways by the compare itself (binary_ng's row / column broadcast; n = 1: a scalar column), one
        # tile row of output. No copy of the last-token row per query: ttnn.repeat of that one-row TILE tensor runs
        # row-major (untilize, repeat, tilize) and stages a whole row of fp32 in L1 twice, 2 x 4 x width B (2 MiB at
        # width 262,144, 1M context: over L1).
        last = ttnn.slice(self._last_tokens, (0, 0, 0, 0), (1, 1, 1, width))
        owns_last = last is not self._last_tokens and width < self._last_tokens.shape[-1]
        unseen = ttnn.gt(last, inputs.query)
        if owns_last:
            ttnn.deallocate(last)
        candidates = ttnn.where(unseen, float("-inf"), scores)
        ttnn.deallocate(unseen)
        ttnn.deallocate(scores)
        out = self._row_major_bf16(candidates)
        ttnn.deallocate(candidates)
        return out

    def _put_head_rows(self, n):
        """head_sum_rows(n, n_heads) on every chip: bf16 TILE [1, 1, n, 32] (0 / 1: exact in bf16)."""
        return ttnn.from_torch(
            head_sum_rows(n, self.cfg.n_heads)[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _score_plan(self, n, width):
        """The program configs of _fast_block_scores for n queries at this width ((qsa_scores, qsa_head_sum), see
        tt/matmul_configs.py qsa_score_configs), or None for the stacked _block_scores: fast_scores off, no head-sum
        rows for n (the stacked heads exceed one tile row), or a config failing the host checks (logged once). Kept
        per (n, width): host objects only, so a trace capture may ask for them."""
        c = self.cfg
        if not c.fast_scores or n not in getattr(self, "_head_rows", {}):
            return None
        plans = self.__dict__.setdefault("_score_plans", {})
        if (n, width) not in plans:
            configs, problems = qsa_score_configs(width, n, c.n_heads, c.head_dim, self.grid)
            if problems:
                logger.warning(f"QSA fast block scores, n {n} width {width}: {'; '.join(problems)}: stacked scores")
            plans[(n, width)] = None if problems else configs
        return plans[(n, width)]

    def _fast_block_scores(self, q, blocks, plan):
        """_block_scores (relu(q . block_k) summed over the heads, / sqrt(head_dim)) for one tile row of stacked heads,
        without its reshape of the scores and its head sum over a transposed copy: q [1, n_heads, n, head_dim] (the
        caller's), blocks [1, 1, width, head_dim] -> fp32 [1, 1, n, width].
        1. The heads stacked query-major on the rows (row i * n_heads + h: q transposed to [1, n, n_heads, head_dim]
           when n > 1, then reshaped), padded with zero rows to the tile: one width-split matmul against the blocks,
           relu fused (plan[0]): fp32 [1, 1, 32, width], the padding rows' scores relu(0) = 0. The same scores as
           _block_scores' matmul + relu (a row's dot product does not depend on its place).
        2. head_sum_rows [n, 32] times those scores (plan[1]): row i = sum over h of row i * n_heads + h, the heads in
           order and contiguous, so every query's heads sit as a decode's do (columns 0 .. n_heads - 1, shifted by a
           multiple of n_heads): a verify row sums its heads in the decode's grouping (head_sum_rows). fp32 [1, 1, n,
           width].
        3. The scale, as _block_scores applies it (fp32)."""
        c = self.cfg
        n = q.shape[-2]
        rows = c.n_heads * n
        temps = []  # made here and freed after the scores matmul (q is the caller's)
        query_major = q
        if n > 1:  # [1, n, n_heads, head_dim]: query i's heads on contiguous rows
            query_major = ttnn.transpose(q, 1, 2)
            temps.append(query_major)
        stacked = ttnn.reshape(query_major, (1, 1, rows, c.head_dim))
        if not _shares_buffer(stacked, query_major):  # moved rows: a tensor of its own; else a view
            temps.append(stacked)
        padded = ttnn.TILE_SIZE - rows
        if padded:
            stacked = ttnn.pad(stacked, [(0, 0), (0, 0), (0, padded), (0, 0)], 0.0)
            temps.append(stacked)
        s = ttnn.matmul(
            stacked,
            blocks,
            transpose_b=True,
            dtype=ttnn.float32,
            program_config=plan[0],
            compute_kernel_config=COMPUTE_HIFI4,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for t in temps:
            ttnn.deallocate(t)
        summed = ttnn.matmul(
            self._head_rows[n],
            s,
            dtype=ttnn.float32,
            program_config=plan[1],
            compute_kernel_config=COMPUTE_HIFI4,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(s)
        out = ttnn.multiply(summed, c.head_dim**-0.5)
        ttnn.deallocate(summed)
        return out

    @staticmethod
    def _row_major_bf16(scores):
        """fp32 TILE scores -> the bf16 ROW_MAJOR rows topk_large_indices takes (the caller keeps scores)."""
        bf = ttnn.typecast(scores, ttnn.bfloat16)
        rm = ttnn.to_layout(bf, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(bf)
        return rm

    def _topk_tokens(self, candidates):
        """topk_large_indices of the bf16 ROW_MAJOR candidates [1, 1, n, width] (the caller's): block_topk blocks per
        row expanded to their ratio tokens, SENTINEL for a row's missing blocks (fewer finite candidates than
        block_topk; a valid block id is below 2^31, so its top bit marks the sentinels) -> uint32 [1, 1, n, budget]."""
        c = self.cfg
        return ttnn.experimental.topk_large_indices(candidates, k=c.block_topk, expand_ratio=c.compress_ratio)

    def _store_blocks(self, sums, cos, sin, indices, rows=None):
        """Pooled keys of the blocks the running sums complete (sum / ratio, k_layernorm, RoPE at the block start) into
        the block cache: sums fp32 [1, 1, n, head_dim] (the sum after each of n tokens), cos / sin [1, 1, n, rope_dim]
        at each one's block start, indices: n int32 [1, 1, 1, 1] block rows (-1: the block does not complete there, or
        the chip does not take that token: skip). Row-wise up to the cache writes. rows (a verify pass, n > 1: the same
        indices as one int32 [n], VerifyAttentionRows.store_rows): all n rows in one paged_update_cache, each row a
        "user" of the shared cache (share_cache); else one paged_update_cache per row (a decode: one)."""
        c = self.cfg
        pooled = ttnn.typecast(ttnn.multiply(sums, 1.0 / c.compress_ratio), ttnn.bfloat16)
        normed = self._norm(pooled, self.k_norm)
        ttnn.deallocate(pooled)
        block = apply_partial_rope_prefill(normed, cos, sin, 1, c.rope_dim)  # [1, 1, n, D]
        ttnn.deallocate(normed)
        n = block.shape[-2]
        assert len(indices) == n, f"{len(indices)} block indices for {n} sums"
        if rows is not None and n > 1:
            self._store_block_rows(block, rows)
            return
        for t, store_index in enumerate(indices):
            one = block if n == 1 else ttnn.slice(block, (0, 0, t, 0), (1, 1, t + 1, c.head_dim))
            row = ttnn.to_memory_config(one, self._row_shard())
            if one is not block:
                ttnn.deallocate(one)
            index = ttnn.reshape(store_index, (1,))
            ttnn.experimental.paged_update_cache(self._block_cache, row, update_idxs_tensor=index)
            ttnn.deallocate(row)
        ttnn.deallocate(block)

    def _store_block_rows(self, block, rows):
        """The n block keys block bf16 [1, 1, n, head_dim] (consumed) into the block cache at rows (int32 [n], -1: skip)
        in one paged_update_cache: row t is user t of a shared cache (share_cache: the users' rows go into the one
        cache, the kernel's cores take them one after the other, each reading the cache tile after the previous one
        wrote it, so two rows in one 32-row tile keep both). The same rows land as with one write per row: the op
        copies each user's row into its cache row unchanged (the decode's write), and the transpose only moves rows.
        A pass of n <= compress_ratio inputs closes at most one block per chip; the others skip."""
        n = block.shape[-2]
        users = ttnn.transpose(block, 1, 2)  # [1, n, 1, D]: one row per user, as paged_update_cache takes them
        ttnn.deallocate(block)
        sharded = ttnn.to_memory_config(users, self._row_shard(n))  # one row (a 32-row tile) per core
        ttnn.deallocate(users)
        ttnn.experimental.paged_update_cache(self._block_cache, sharded, update_idxs_tensor=rows, share_cache=True)
        ttnn.deallocate(sharded)

    def _row_shard(self, cores=1):
        """Block keys [1, cores, 1, head_dim] as paged_update_cache wants them: height-sharded, one key (a tile row) per
        core; one core is (0, 0) (the decode's write)."""
        if cores == 1:
            grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        else:
            grid = ttnn.num_cores_to_corerangeset(cores, self.mesh.compute_with_storage_grid_size(), row_wise=True)
        return ttnn.create_sharded_memory_config(
            shape=(ttnn.TILE_SIZE, self.cfg.head_dim),
            core_grid=grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def _block_tokens_keep_sentinels(self, scores):
        """As _block_tokens, for rows that may have fewer candidates than block_topk (fp32 TILE scores, -inf on the
        blocks a row may not pick): _topk_tokens of their bf16 row-major copy."""
        rm = self._row_major_bf16(scores)
        out = self._topk_tokens(rm)
        ttnn.deallocate(rm)
        return out


class _FullHeads:
    """The model args as TPAttention sees them when one chip runs every head: TP 1, one user per chip."""

    def __init__(self, args):
        self._args = args

    # The TP-tuned program configs and sharded weight layouts are for the per-device head slice: off. The full-head
    # decode configs are Qwen38SlotAttention's own (_qkv, _wo_proj).
    OFF = ("proj_1d_decode", "attn_qkv_fused_weight_memcfg", "attn_qg_weight_memcfg", "attn_wo_weight_memcfg")

    def __getattr__(self, name):
        if name == "n_local_heads":
            return self._args.n_heads
        if name == "n_local_kv_heads":
            return self._args.n_kv_heads
        if name == "tp":
            return 1
        if name == "max_batch_size":
            return 1
        if name in self.OFF:
            return None
        return getattr(self._args, name)


def load_attention_weights_full(mesh, sd, args, cache_dir=None):
    """One attention layer's weights, whole on every chip (the TPAttention names: wqkv = q_proj with q / gate
    interleaved per head, wk, wv, or with args.fused_input_proj one wqkv_fused [q | k | v | gate]; wo; zero-centred
    q / k norms as 1 + w)."""
    cache_dir = None if cache_dir is None else Path(cache_dir)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def put(name, w):
        return ttnn.as_tensor(
            w.to(torch.bfloat16).T.contiguous(),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            cache_file_name=None if cache_dir is None else str(cache_dir / f"{name}.full"),
        )

    if getattr(args, "fused_input_proj", False):
        # One [q | k | v | gate] input projection (qwen36 prepare_attn_qkv_deint with every head on the chip): the
        # q / k / v block feeds nlp_create_qkv_heads whole and the gate trails (TPAttention._qkv's fused layout).
        hd, n_kv = args.head_dim, args.n_kv_heads
        fused = tpc.prepare_attn_qkv_deint(
            sd["q_proj.weight"], sd["k_proj.weight"], sd["v_proj.weight"], args.n_heads, hd, n_kv * hd, 1
        )
        projections = {"wqkv_fused": put("wqkv_fused_qkvg", fused)}
    else:
        projections = {
            "wqkv": put("wqkv", sd["q_proj.weight"]),
            "wk": put("wk", sd["k_proj.weight"]),
            "wv": put("wv", sd["v_proj.weight"]),
        }
    return {
        **projections,
        "wo": put("wo", sd["o_proj.weight"]),
        "q_norm": tpc.replicate(sd["q_norm.weight"].to(torch.float32) + 1.0, mesh, None),
        "k_norm": tpc.replicate(sd["k_norm.weight"].to(torch.float32) + 1.0, mesh, None),
    }


# Task 50's op-count items 1 and 2; keep partial RoPE for slot attention.
SLOT_ATTENTION_OPTS = AttentionOpts(full_head_rope=False)


def verify_row(x, t):
    """Row t of a projection over a verify pass's rows [1, heads, n, W] -> [1, heads, 1, W] (input t's). None stays
    None: with the fused input projection (TEN-49) _qkv returns (qkv, gate, None), the None telling the head split
    the layout."""
    if x is None:
        return None
    return ttnn.slice(x, (0, 0, t, 0), (1, x.shape[1], t + 1, x.shape[-1]))


class Qwen38SlotAttention(AttentionOpsMixin, TPAttention):
    def __init__(
        self,
        mesh,
        args,
        sd,
        tt_ccl,
        cache_dir=None,
        indexer_cfg=None,
        kv_dtype=ttnn.fp8_e4m3,
        opts=SLOT_ATTENTION_OPTS,
        decode_matmul_configs=False,
    ):
        """sd: one layer's self_attn weights (HF names relative to `self_attn.`). cache_dir: weight cache directory
        (the indexer's in its indexer/ subdirectory). kv_dtype: the KV cache rows (fp8_e4m3 or bfloat16).
        opts: AttentionOpts items 1 and 2 (full_head_rope must stay off here). decode_matmul_configs: the k / v and
        output projections on their DECODE_CONFIGS configs (tt/matmul_configs.py; the decoder layer passes
        decoder_layer.projection_decode_configs)."""
        assert not opts.full_head_rope, "the one-user-per-chip attention keeps the partial RoPE"
        full = _FullHeads(args)
        super().__init__(mesh, full, load_attention_weights_full(mesh, sd, args, cache_dir), tt_ccl)
        assert not self._dram_sharded and not self._fused_qkv, "one chip per user uses interleaved projections"
        if getattr(args, "fused_input_proj", False):
            # TPAttention's fused path on the interleaved [q | k | v | gate] weight: one input matmul and the
            # single-input head split, prefill and decode. Never the fused all-gather matmul: x is this chip's own
            # user, whole (and the QSA indexer reads the same x).
            self._fused_qkv = self._qg_deint = True
            self._fuse_agmm = False
        assert self.NH % self.NKV == 0, f"{self.NH} query heads over {self.NKV} KV heads"
        # A prefill pass writes whole 128-token chunks (the last one padded): they must end inside the caches, whose
        # per-chip write (update_padded_kv_cache with a device-side position) the host cannot bound-check.
        assert args.max_seq_len % 128 == 0, f"max_seq_len {args.max_seq_len} must be a multiple of 128"
        self.model_args = args
        self.decode_matmul_configs = decode_matmul_configs
        self.grid = mesh.compute_with_storage_grid_size()
        self.group = self.NH // self.NKV
        self.kv_dtype = kv_dtype
        indexer_sd = sd.sub("indexer.") if hasattr(sd, "sub") else substate(sd, "indexer")
        self.indexer = SlotQSAIndexer(
            mesh,
            indexer_cfg or IndexerConfig.from_args(args),
            indexer_sd,
            cache_dir=None if cache_dir is None else Path(cache_dir) / "indexer",
        )
        self.kv_caches = None
        self.opts = opts
        # The decode KV write per head from the head-transposed k / v (run_config KV_WRITE_TRANSPOSED_ENV, on: an
        # optimization, the same rows bitwise; off: the old dim-2 head slices, for comparing on the Galaxy).
        self.kv_write_transposed = getattr(args, "kv_write_transposed", True)
        self.init_norm_weights(mesh, sd["q_norm.weight"], sd["k_norm.weight"])

    def _decode_1d(self, x, weight, config):
        """A decode projection with its full-head config (tt/matmul_configs.py), output in DRAM as qwen36's decode
        branches."""
        return tpc.matmul_1d_decode(x, weight, config, self.compute_cfg, out_memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _qkv(self, x):
        """q+gate / k / v. With decode_matmul_configs a decode step runs k and v on their config (tt/matmul_configs.py
        "slot_kv"); q+gate (and the fused [q | k | v | gate] weight) keep the default program, which the 1D config
        does not beat."""
        if self._fused_qkv:
            return super()._qkv(x)
        tw = self.tw
        k_config = call_program_config(self.decode_matmul_configs, "slot_kv", x, tw["wk"], self.grid)
        v_config = call_program_config(self.decode_matmul_configs, "slot_kv", x, tw["wv"], self.grid)
        if k_config is None or v_config is None:
            return super()._qkv(x)
        return (
            self._col_proj(x, tw["wqkv"], None),
            self._decode_1d(x, tw["wk"], k_config),
            self._decode_1d(x, tw["wv"], v_config),
        )

    def _col_proj(self, x, weight, decode_progcfg):
        """qwen36's interleaved projection. A prefill chunk whose whole per-core output block is too close to a
        core's L1 takes its program config from the shapes (tt/matmul_configs.py prefill_2d_config): ttnn would size
        that block from the L1 free at the call, and the same call could then compile a second program after the
        traces were captured (the folded projection of a 1792-token row-split step, the last step of a prompt that
        ends at max_seq_len)."""
        config = None
        if x.shape[-2] > tpc.TILE_SIZE and x.dtype == ttnn.bfloat16:
            fp32_acc = getattr(self.compute_cfg, "fp32_dest_acc_en", True)
            config = prefill_2d_config(
                x.shape[-2], x.shape[-1], weight.shape[-1], weight.dtype, self.grid, fp32_acc=fp32_acc
            )
        if config is None:
            return super()._col_proj(x, weight, decode_progcfg)
        return ttnn.linear(
            x,
            weight,
            compute_kernel_config=self.compute_cfg,
            program_config=config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _wo_proj(self, x, weight):
        """The output projection: with decode_matmul_configs a decode step runs its config (tt/matmul_configs.py
        "slot_wo"), else qwen36's (the default program, proj_1d_decode being off)."""
        config = call_program_config(self.decode_matmul_configs, "slot_wo", x, weight, self.grid)
        if config is None:
            return super()._wo_proj(x, weight)
        return self._decode_1d(x, weight, config)

    def reset_state(self):
        """Allocate the per-chip caches (kept across users: a query reads only rows its user wrote)."""
        if self.kv_caches is None:
            self.kv_caches = [
                SparseKVCache(
                    self.mesh, self.model_args.max_seq_len, self.HD, dtype=self.kv_dtype, headroom=VERIFY_KV_HEADROOM
                )
                for _ in range(self.NKV)
            ]
            self.indexer.reset_state(self.model_args.max_seq_len)

    def set_rope_offset(self, offset):
        """Tests: the users' RoPE positions start at offset (callers pass cos / sin from there) while the caches stay
        indexed from 0, as HF with offset position ids and no earlier tokens. A multiple of the QSA block size."""
        assert offset % self.indexer.cfg.compress_ratio == 0, f"rope offset {offset}"
        self.reset_state()  # first: the indexer's reset_state clears the offset
        self.indexer._rope_offset = offset

    def _own_segment(self, x):
        """Row residual [1, 1, cols * N, dim] (replicated over the row) -> this chip's user's [1, 1, N, dim]. A TILE
        tensor splits only at whole tiles, so a segment of fewer rows (decode: one token per user) is cut row-major."""
        axis = self.model_args.tp_axis
        if (x.shape[-2] // self.mesh.shape[axis]) % ttnn.TILE_SIZE == 0:
            return ttnn.mesh_partition(x, dim=2, cluster_axis=axis)
        rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        part = ttnn.mesh_partition(rm, dim=2, cluster_axis=axis)
        ttnn.deallocate(rm)
        out = ttnn.to_layout(part, ttnn.TILE_LAYOUT)
        ttnn.deallocate(part)
        return out

    def _gather_row(self, y):
        """Each chip's [1, 1, N, dim] -> the row's [1, 1, cols * N, dim] in user order, on every chip of the row.

        A TILE tensor whose N rows are not whole tiles (a decode step's one row per chip) is gathered row-major
        (untilize, ttnn's native all_gather, tilize): tiled, the gather dim holds tile padding and ttnn runs its
        "composite all_gather" (all_broadcast, then a concat on the padded dim, itself untilize / concat / tilize of
        every part). The same rows; on the verify pass this route (d4e229977c) took the attention mixer's extra over
        plain from 0.249 to 0.014 ms per layer (Galaxy, 2026-11-27). Whole tiles (prefill chunks) gather tiled."""
        axis = self.model_args.tp_axis
        dram = ttnn.DRAM_MEMORY_CONFIG
        if y.layout == ttnn.TILE_LAYOUT and y.shape[-2] % ttnn.TILE_SIZE != 0:
            rm = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
            gathered = ttnn.all_gather(rm, dim=2, cluster_axis=axis, memory_config=dram)
            ttnn.deallocate(rm)
            out = ttnn.to_layout(gathered, ttnn.TILE_LAYOUT, memory_config=dram)
            ttnn.deallocate(gathered)
            return out
        return ttnn.all_gather(y, dim=2, cluster_axis=axis, memory_config=dram)

    def forward_prefill_slots(self, x_row, cos, sin, chunk: PrefillChunk):
        """A prefill chunk of the new users. x_row [1, 1, cols * N, dim], cos / sin [1, 1, N, rope_dim] at the
        chunk's positions -> [1, 1, cols * N, dim]."""
        self.reset_state()
        tw, NH, NKV = self.tw, self.NH, self.NKV
        x = self._own_segment(x_row)
        N = x.shape[-2]
        indices = self.indexer.prefill(x, cos, sin, chunk)
        qg, kp, vp = self._qkv(x)
        ttnn.deallocate(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, N)
        q, k = self._qk_norm(q, k)
        q = apply_partial_rope_prefill(q, cos, sin, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos, sin, NKV, self.rope_dim)
        for g, cache in enumerate(self.kv_caches):
            k_g = ttnn.slice(k, (0, g, 0, 0), (1, g + 1, N, self.HD))
            v_g = ttnn.slice(v, (0, g, 0, 0), (1, g + 1, N, self.HD))
            cache.write_at(k_g, v_g, chunk.rows)
            ttnn.deallocate(k_g)
            ttnn.deallocate(v_g)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        attn = self._attend_groups(q, indices)
        ttnn.deallocate(q)
        ttnn.deallocate(indices)
        attn = self._concat_heads(attn)
        gated = self._gated(attn, gate_flat, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        y = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        out = self._gather_row(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(y)
        return out

    def forward_prefill_split(self, x, cos, sin, step):
        """One step of a row-split prefill of ONE user (tt/row_split.py, Qwen38FlashNextModel.prefill_slot_split).
        x [1, 1, C, dim]: on mesh row r the step's tokens of row r (replicated over the row); cos / sin
        [1, 1, C, rope_dim] at their positions (per row) -> [1, 1, C, dim], replicated over the row.

        Every chip of row r runs the whole block for row r's tokens (the weights are whole on every chip), so the
        output needs no row gather. The step's K / V of all rows are written to every chip's KV caches before any
        chip attends, so each row's queries see the whole sequence up to themselves, and the user's own chip ends with
        its complete caches. This overwrites every other slot's caches: the caller makes sure no other slot is in use.
        """
        self.reset_state()
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        N = x.shape[-2]
        assert N == step.chunk, f"attention split prefill of {N} tokens, step chunk {step.chunk}"
        indices = self.indexer.forward_prefill_split(x, cos, sin, step)
        qg, kp, vp = self._qkv(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, N)
        L1 = ttnn.L1_MEMORY_CONFIG
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_prefill(q, cos, sin, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos, sin, NKV, self.rope_dim)
        for g, cache in enumerate(self.kv_caches):
            k_g = ttnn.slice(k, (0, g, 0, 0), (1, g + 1, N, HD))
            v_g = ttnn.slice(v, (0, g, 0, 0), (1, g + 1, N, HD))
            k_all = step.mesh_split.gather_rows(k_g, dim=2)  # [1, 1, rows * C, HD], positions step.start ..
            v_all = step.mesh_split.gather_rows(v_g, dim=2)
            for t in (k_g, v_g):
                ttnn.deallocate(t)
            # At a device position (not a slice start): the program is the same wherever the step starts.
            cache.write_at(k_all, v_all, step.start_positions())
            ttnn.deallocate(k_all)
            ttnn.deallocate(v_all)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        attn = self._attend_groups(q, indices)
        ttnn.deallocate(q)
        ttnn.deallocate(indices)
        attn = self._concat_heads(attn)
        gated = ttnn.multiply(attn, ttnn.sigmoid(gate_flat, memory_config=L1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        y = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        out = ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG)
        if out is not y:  # to_memory_config returns y itself when it is already in DRAM
            ttnn.deallocate(y)
        return out

    def forward_decode_slots(self, x_row, cos, sin, rows, positions, active, qsa=None):
        """One token per chip. x_row [1, 1, cols, dim]; cos / sin [1, 1, 1, rope_dim] per chip (apply_partial_rope
        decode layout); rows: uint32 per chip, the KV row to write (SKIP: inactive); positions / active: the host
        view (tt/slots.py); qsa: the step's QSADecodeInputs, shared by the model's attention layers (None: built from
        positions / active) -> [1, 1, cols, dim]."""
        self.reset_state()
        x = self._own_segment(x_row)  # [1, 1, 1, dim]
        projected = self._project_rows(x)
        ttnn.deallocate(x)
        flat = self._decode_projected(*projected, cos, sin, rows, positions, active, qsa)
        y = self._wo_proj(flat, self.tw["wo"])
        ttnn.deallocate(flat)
        y = ttnn.reshape(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG), (1, 1, 1, y.shape[-1]))
        out = self._gather_row(y)
        ttnn.deallocate(y)
        return out

    def _project_rows(self, x):
        """Every projection of the block that is row-wise, over the rows x [1, 1, N, dim] of the chip's user ->
        (indexer queries [1, n_heads, N, head_dim], indexer keys [1, 1, N, head_dim], qg, kp, vp as _qkv)."""
        iq, ik = self.indexer._project(x)
        qg, kp, vp = self._qkv(x)
        return iq, ik, qg, kp, vp

    def _capture_indices(self, indices):
        """The selected token indices to the host for QSA parity validation, when enabled (_capture_qsa_indices)."""
        if getattr(self, "_capture_qsa_indices", False):
            raw = ttnn.to_torch(
                indices,
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    self.mesh,
                    mesh_shape=self.mesh.shape,
                    dims=(0, 1),
                ),
            )
            self._debug_qsa_indices = raw.reshape(*self.mesh.shape, *raw.shape[2:]).cpu().clone()

    def _decode_projected(self, iq, ik, qg, kp, vp, cos, sin, rows, positions, active, qsa):
        """The decode step of one token per chip between its projections (_project_rows of one row, all consumed) and
        the output projection: QSA indices, heads, norms, RoPE, KV write, attention, output gate -> the gated heads
        [1, 1, NH * HD] (wo's input). Arguments after vp as forward_decode_slots."""
        NH, NKV, HD = self.NH, self.NKV, self.HD
        L1 = ttnn.L1_MEMORY_CONFIG
        indices = self.indexer.decode_projected(iq, ik, positions, active, qsa)
        self._capture_indices(indices)
        return self._attend_projected(indices, qg, kp, vp, cos, sin, rows, 1)

    def _attend_projected(self, indices, qg, kp, vp, cos, sin, rows, B):
        """The attention of B rows of the chip's user (decode: 1; a verify pass: its n inputs, P4) between the
        projections qg, kp, vp (_qkv of the B rows) and wo, with their index rows (uint32 [1, 1, B, index_width]): heads,
        norms, RoPE (cos / sin [1, B, 1, rope_dim]), the KV rows (rows .. rows + B - 1) written, then the attention of
        each row over its index rows, output gate -> the gated heads [1, B, NH * HD] (wo's input). All consumed but
        cos, sin, rows. Row b sees only the cache rows its index row lists (<= its own position), so the rows of the
        later inputs written here are invisible to it."""
        NH, NKV = self.NH, self.NKV
        L1 = ttnn.L1_MEMORY_CONFIG
        q, gate, k, v = self._make_heads_decode(qg, kp, vp, B)  # q [1, B, NH, HD], k / v [1, B, NKV, HD]
        q, k = self._qk_norm(q, k)
        q = apply_partial_rope_decode(q, cos, sin, NH, B, self.rope_dim)
        k = apply_partial_rope_decode(k, cos, sin, NKV, B, self.rope_dim)
        self._write_kv(k, v, rows, B)  # before the attention reads them
        q_heads = ttnn.transpose(q, 1, 2)  # [1, NH, B, HD]
        ttnn.deallocate(q)
        attn = self._attend_groups(q_heads, indices)
        ttnn.deallocate(q_heads)
        ttnn.deallocate(indices)
        attn_out = ttnn.to_memory_config(ttnn.transpose(attn, 1, 2), L1)  # [1, B, NH, HD]
        ttnn.deallocate(attn)
        gated = self._gated(attn_out, gate, L1)
        ttnn.deallocate(attn_out)
        ttnn.deallocate(gate)
        return self._concat_heads_decode(gated, B)

    # ------------------------------------------------- verify pass: the whole block over all k + 1 rows (P4)
    def forward_verify_slots(self, x_row, rows: VerifyAttentionRows):
        """A verify pass of n inputs per user through the block once, every op over the chip's user's n rows (P4,
        QWEN38_SPEC_GDN_SCAN, with the indexer's prefix slots: SlotQSAIndexer.prefix_ready): projections (P3), QSA block
        sums / stores / index rows (verify_rows_projected), heads, norms, RoPE, the KV write of the n rows, sparse_sdpa
        with n query rows (causal among the new rows through their index rows), output gate, wo, one row gather.
        x_row [1, 1, n * cols, dim] token-major -> [1, 1, n * cols, dim] token-major, every input's rows equal to
        forward_decode_slots' of that input after the earlier ones. Nothing to snapshot or commit: the block sum is in
        prefix slots, and every KV / block row past a user's accepted inputs is stale until rewritten (stale-row
        invariant: verify_attention_rows)."""
        self.reset_state()
        n = rows.n
        # Up to one tile row the per-row programs are those of one token (rows independent, the same padded tiles).
        assert n <= ttnn.TILE_SIZE, f"{n} verify inputs: more than one tile row"
        x = self._own_verify_rows(x_row, n)  # [1, 1, n, dim]
        iq, ik, qg, kp, vp = self._project_rows(x)
        ttnn.deallocate(x)
        indices = self.indexer.verify_rows_projected(iq, ik, rows)
        flat = self._attend_projected(indices, qg, kp, vp, rows.cos, rows.sin, rows.kv_rows, n)  # [1, n, NH * HD]
        # flat is in L1 (_concat_heads_decode): its DRAM copy is a new buffer, as forward_verify_rows' per input.
        gated = ttnn.to_memory_config(ttnn.reshape(flat, (1, 1, n, flat.shape[-1])), ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(flat)
        y = self._wo_proj(gated, self.tw["wo"])  # n <= one tile row: the decode program of one token
        ttnn.deallocate(gated)
        out = self._gather_verify_rows(y, n)
        ttnn.deallocate(y)
        return out

    def _write_kv(self, k, v, rows, B):
        """k, v [1, B, NKV, HD] (decode heads: B rows of the chip's user, consumed) -> KV head g's cache rows
        rows .. rows + B - 1 (rows: uint32 per chip, SKIP: none). kv_write_transposed: each head is a whole-tile slice on
        dim 1 of the transposed [1, NKV, B, HD] (one transpose per tensor); else the old slice on dim 2, whose head 1 is
        not tile aligned (one row only)."""
        HD = self.HD
        if self.kv_write_transposed:
            k_heads, v_heads = ttnn.transpose(k, 1, 2), ttnn.transpose(v, 1, 2)  # [1, NKV, B, HD]
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            k, v = k_heads, v_heads

            def head(x, g):
                return ttnn.slice(x, (0, g, 0, 0), (1, g + 1, B, HD))

        else:
            assert B == 1, f"the dim-2 head slices write one row, got {B}"

            def head(x, g):
                return ttnn.slice(x, (0, 0, g, 0), (1, 1, g + 1, HD))

        for g, cache in enumerate(self.kv_caches):
            k_g, v_g = head(k, g), head(v, g)  # [1, 1, B, HD]
            cache.write_at(k_g, v_g, rows)
            ttnn.deallocate(k_g)
            ttnn.deallocate(v_g)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

    # ------------------------------------------------- verify pass: the projections over all k + 1 rows (P3)
    def forward_verify_rows(self, x_row, steps, after_input=None):
        """A verify pass of n = len(steps) inputs per user with the row-wise projections in one call each (P3,
        QWEN38_SPEC_GDN_SCAN): the indexer's q/k projection and q / k / v over the n rows of the chip's user, the
        output projection over the n gated rows and one row gather. The rest of the block (QSA indices, norms, RoPE,
        KV write, attention, output gate: _decode_projected) runs per input in order, on row t of the projections, as
        in forward_decode_slots, so each input's KV row and block-sum update land before the next input reads them.
        x_row [1, 1, n * cols, dim] token-major (input t's rows t * cols .. (t + 1) * cols - 1, one per chip);
        steps: per input, an object with cos, sin, rows, positions, active, qsa as forward_decode_slots takes them;
        after_input(t): called after input t's state updates (the verify pass's snapshots)
        -> [1, 1, n * cols, dim] token-major, every input's rows equal to forward_decode_slots' on that input."""
        self.reset_state()
        n = len(steps)
        # Up to one tile row, the projections run the decode programs of one token (_qkv, _wo_proj): row-wise the same.
        assert n <= ttnn.TILE_SIZE, f"{n} verify inputs: more than one tile row"
        x = self._own_verify_rows(x_row, n)  # [1, 1, n, dim]
        projected = self._project_rows(x)
        ttnn.deallocate(x)
        flats = []
        for t, step in enumerate(steps):
            row_t = [verify_row(p, t) for p in projected]
            flat = self._decode_projected(
                *row_t, step.cos, step.sin, step.rows, step.positions, step.active, step.qsa
            )  # [1, 1, NH * HD] L1
            # To DRAM: n of these (a 32 x NH * HD tile row each) would otherwise sit in L1 under the next inputs' SDPA.
            flats.append(ttnn.to_memory_config(ttnn.reshape(flat, (1, 1, 1, flat.shape[-1])), ttnn.DRAM_MEMORY_CONFIG))
            ttnn.deallocate(flat)
            if after_input is not None:
                after_input(t)
        for p in projected:
            if p is not None:  # the fused projection's vp sentinel (verify_row)
                ttnn.deallocate(p)
        gated = ttnn.concat(flats, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [1, 1, n, NH * HD]
        for f in flats:
            ttnn.deallocate(f)
        y = self._wo_proj(gated, self.tw["wo"])  # n <= one tile row: the decode program of one token
        ttnn.deallocate(gated)
        out = self._gather_verify_rows(y, n)
        ttnn.deallocate(y)
        return out

    def _own_verify_rows(self, x_row, n):
        """Token-major row residual [1, 1, n * cols, dim] (replicated over the row) -> this chip's user's n rows
        [1, 1, n, dim] in input order: as _own_segment of each input, in one partition (row-major, a segment is one
        row of each input)."""
        axis = self.model_args.tp_axis
        cols, dim = self.mesh.shape[axis], x_row.shape[-1]
        assert x_row.shape[-2] == n * cols, f"verify rows {tuple(x_row.shape)}: expected {n} x {cols} rows"
        rm = ttnn.to_layout(x_row, ttnn.ROW_MAJOR_LAYOUT)
        part = ttnn.mesh_partition(ttnn.reshape(rm, (1, n, cols, dim)), dim=2, cluster_axis=axis)  # [1, n, 1, dim]
        ttnn.deallocate(rm)
        out = ttnn.to_layout(ttnn.reshape(part, (1, 1, n, dim)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(part)
        return out

    def _gather_verify_rows(self, y, n):
        """Each chip's n output rows [1, 1, n, dim] -> the row's [1, 1, n * cols, dim] token-major (input t's rows in
        user order), on every chip of the row: _gather_row of each input, in one gather over [1, n, 1, dim].

        The gather runs row-major: a ROW_MAJOR row is one page, so [1, n, 1, dim] is a view of the untilized rows and
        the gather on dim 2 is ttnn's native all_gather. Tiled, that dim is one row of a 32-row tile and ttnn takes its
        "composite all_gather: tile padding" path (all_broadcast + concat), and the rows had to be tilized for it and
        untilized after: 3 data-movement ops instead of 6, the same rows."""
        dim = y.shape[-1]
        rm = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
        gathered = self._gather_row(ttnn.reshape(rm, (1, n, 1, dim)))  # [1, n, cols, dim] row-major
        ttnn.deallocate(rm)
        cols = gathered.shape[-2]
        out = ttnn.to_layout(ttnn.reshape(gathered, (1, 1, n * cols, dim)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(gathered)
        return out

    def _attend_groups(self, q, indices):
        """q [1, NH, S, HD]: query heads g * group .. (g + 1) * group - 1 attend over KV head g's cache rows."""
        S = q.shape[2]
        outs = []
        for g, cache in enumerate(self.kv_caches):
            q_g = ttnn.slice(q, (0, g * self.group, 0, 0), (1, (g + 1) * self.group, S, self.HD))
            outs.append(cache.attend(q_g, indices, self.scale))
            ttnn.deallocate(q_g)
        out = ttnn.concat(outs, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for o in outs:
            ttnn.deallocate(o)
        return out
