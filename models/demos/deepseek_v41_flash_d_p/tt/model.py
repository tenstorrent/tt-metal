# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash, the all-device model (assemble step M.1): the hidden state stays on the device from the
embedding to the final norm, every block runs ``run_block`` over the reference's block graph
(reference/ds41_ref.py:block_steps) with the validated device modules (one profiler section per step).

Resting layout between steps (components.yaml header, tt/layout.py): per chip (r, c) of the SP x TP mesh

    block boundary (in / x / out)  ``DevH``: streams [1, 1, S/SP, 4 x H/TP] (stream-major; bf16 under
                                   BF16_ACTIVATIONS=on (P.20), else fp32) + the pending pre [1, 1, S/SP, 4] fp32
                                   (row-split, replicated over TP; DS41-3)
    h_mid                          streams [1, 1, S/SP, 4 x H/TP] (the streams' dtype)
    mHC mixes                      [1, 1, S/SP, 24] fp32, replicated over TP
    attn_in / attn_norm / ffn_in   [1, 1, S/SP, H/TP] (hidden split; bf16 under BF16_ACTIVATIONS=on, else fp32)
    q_resid / kv                   [1, 1, S/SP, 1280] (bf16 under BF16_ACTIVATIONS=on, else fp32) / [1, 1, S/SP, 512]
                                   bf16 (row-split, TP-replicated)
    ffn_norm                       [1, 1, S/SP, H/TP] (the fused MoE head gathers x itself)
    the MoE layer                  one MoE block call in the experts step (tt/moe_block_v2_adapter.py, tt/MOE_BLOCK.md):
                                   [1, 1, S/SP, H/TP] bf16, handed on by moe_add

Rows are the chunk's natural blocks: mesh row r holds positions [start + r S/SP, start + (r + 1) S/SP).

ATTN_SP32 (P.10): attn_norm, q_resid and kv are the chip's own rows with whole hidden rows instead,
[1, 1, S/(SP TP), H | 1280 | 512] (mesh column c: rows [c S/(SP TP), (c+1) S/(SP TP)) of its row block, the rows
sparse_sdpa reads): one all_to_all of attn_in over TP before a local attn_norm (tt/common.cols_to_rows); the
attention's exit all_to_all (ATTN_SP32_PROJ, P.9) returns to the hidden split.

OWN_ROWS (P.23): the whole residual rests on those rows. Per chip (r, c), rows
[(r TP + c) S/(SP TP), (r TP + c + 1) S/(SP TP)) with every column (tt/layout.own_rows_to_device):

    block boundary / h_mid         streams [1, 1, S/(SP TP), 4 x H] (stream-major) + the pending pre [.., 24] fp32
    mHC mixes, attn_in / ffn_in    [1, 1, S/(SP TP), 24] / [.., H]: hc_fn whole on every chip, no TP exchange
    attn_norm / ffn_norm           local whole-row norms; attn_out the attention's own rows (no exit all_to_all)
    engram_kv                      [1, 1, S/(SP TP), 5 x H]: one all_to_all of the projection (tt/engram_kv.py)
    MoE                            MoEOptions residual "owners": x and the output the chip's own rows
    final norm                     [1, 1, S/(SP TP), H]
The embedding's [S/SP, H/TP] rows go through one all_to_all over TP a chunk.

What the assembled model shares between steps (no host work per chunk; agent rule 5):
  * q_a and kv: one fused [wq_a | wkv] projection (tt/q_a.TtQa.with_proj -> tt/kv.TtWindowKv.from_proj): one matmul,
    one exchange.
  * RoPE tables: one per rope type (ratio 0 / compressed), the compressed-row tables per ratio, the window tables and
    the sparse index permutations: built once at load, sliced on the device per chunk.
  * Per-layer state (DS41DeviceState): the served caches (0_window_kv per layer; compress / index per KV source),
    each index source's device top-k per chunk start (the readers of the chunk take it; the ladder's state check
    reads them back), the candidate source's device pool per chunk start, the engram tail (host state per slot).
  * Engram rows: the model's host input (components.yaml engram_rows, CPU): hashed, looked up and sent to the device
    in ``begin_chunk(tokens, start)``, before the first layer; the engram_rows step only hands that tensor on.
"""

from __future__ import annotations

import importlib
import time

import torch

import ttnn
from models.demos.common.bringup.reference.interface import Ctx, run_block

# DS41-311 (PB.HG): the package attribute fresh after a runner reload
importlib.import_module(__package__ + ".history_gather")
from . import ccl, ffn_feed, history_gather, host_alloc, index_keys, single_gather
from .attention import TtWindowAttention, TtWindowCache, WindowTables, attention_weights, snapshot_cap, window_keep
from .ccl import dealloc
from .collapse import TtHcCollapse
from .common import DRAM, SP_AXIS, TP_AXIS, act_dtype, cols_to_rows, set_load_layer, stream_dtype
from .compressor import (
    CompressRope,
    FusedRecords,
    TtCompressCaches,
    TtCompressor,
    compressor_weights,
    config_names,
    reindex_alias,
    reindex_layers,
)
from .cores import dm_grid, from_torch, init_caps, sub_cores
from .engram import TtEngramRows
from .engram_add import build_engram_add
from .engram_kv import build_engram_kv
from .experts import pinned_upload
from .indexer import TtCandidateIndexer, TtReindexer, build_indexer, topk_local
from .kv import TtWindowKv, attn_in_weights, rope_freqs
from .layout import HC, own_rows_to_device, own_rows_to_host, row_split_to_host
from .mhc import NG, build_hc
from .norm import TtDistributedRmsNorm, build_norm
from .page_copy import ServerIds
from .q_a import TtAttnInProj, TtQa
from .residual import build_residual
from .rope import RopeTable
from .settings import serving_load, settings
from .sparse_attention import ChunkMemo, SparseIndexTables, TtSparseAttention

NONE_ID = 0xFFFFFFFF  # the device's "no index" (top-k / candidate pads)


class DevH:
    """A block boundary on the device: the 4 mHC streams and the pending pre (DS41-3). MHC_FUSED=on: ``pre`` is the
    whole [S/SP, 24] mixes of the previous ffn_hc (pre in columns 0..3; layer 0: one-hot), and ``stats`` may carry
    (layer, row): this chip's partial hc row [S/SP, 32] of the streams for that layer's attn_hc, emitted by the
    previous residual's mhc_post pass (used only by that layer, freed with the boundary). POST_COLLAPSE=on (P.34):
    ``row`` is that attn_hc's finished (hc, y) instead (mhc_post collapse_pre=; load-time site buffers)."""

    __slots__ = ("streams", "pre", "stats")

    def __init__(self, streams: ttnn.Tensor, pre: ttnn.Tensor, stats=None):
        self.streams, self.pre, self.stats = streams, pre, stats

    def tensors(self):
        if self.stats is None:
            return [self.streams, self.pre]
        row = self.stats[1]
        return [self.streams, self.pre] + (list(row) if isinstance(row, tuple) else [row])

    def take_stats(self, layer: int):
        """The partial row for ``layer``'s attn_hc (POST_COLLAPSE=on: its (hc, y)), or None (none emitted, or for
        another layer)."""
        if self.stats is None or self.stats[0] != layer:
            return None
        row, self.stats = self.stats[1], None
        return row


class Skipped:
    """DECODER_SKIP=exact (P.30): what layer 20's KV projection and the skipped layers 21-39 return on a chunk that is not the last
    (``final_norm`` hands it on)."""

    __slots__ = ()


SKIPPED = Skipped()


class TailH(DevH):
    """DECODER_SKIP=replay128 (P.31): a block boundary of the decoder tail, in the tail model's geometry (the tail
    chunk [dec_start, dec_start + tail_chunk), its real rows [dec_start, end) on the first chips; TtDS41Model._tail_at).
    """

    __slots__ = ()


class TailHidden:
    """DECODER_SKIP=replay128 (P.31): the final norm of the decoder tail: ``t`` [1, 1, tail_chunk / (SP TP), H] (the tail
    model's own rows), its rows the positions [start, start + tail_chunk), real up to ``end``."""

    __slots__ = ("t", "start", "end")

    def __init__(self, t, start: int, end: int):
        self.t, self.start, self.end = t, int(start), int(end)


_NO_IDS: frozenset = frozenset()


def _no_cpu(name):
    raise AssertionError(f"step {name} has no device module (all-device model)")


class Keep:
    """A step output the per-layer state owns (a served-cache marker, a top-k kept for this chunk's readers): the
    block's freeing never touches it."""

    __slots__ = ("value",)

    def __init__(self, value=None):
        self.value = value


def _tensors(v) -> list:
    if isinstance(v, ttnn.Tensor):
        return [v]
    if isinstance(v, DevH):
        return v.tensors()
    if isinstance(v, TailHidden):
        return [v.t]
    if isinstance(v, (tuple, list)):
        return [t for x in v for t in _tensors(x)]
    return []  # Keep, None, markers


def _free(v, protect: set[int] = frozenset()) -> None:
    keep = ccl._KEEP  # LEAN_PY (P.66): a load-time tensor (ccl._KEEP) is skipped before the pybind is_allocated query
    for t in _tensors(v):
        i = id(t)
        if i not in protect and i not in keep and t.is_allocated():
            dealloc(t)


def _ids_to_host(t: ttnn.Tensor, mesh, per_chip: bool = False) -> torch.Tensor:
    """A row-split, TP-replicated uint32 index tensor [1, 1, W, k] -> host [S, k] int32, 0xFFFFFFFF -> -1 (harness
    boundary: the ladder's state read-back). ``per_chip`` (INDEXER_TOPK_LOCAL=on, P.8): [1, 1, Sq, k] of the chip's
    own query rows (chip (r, c) = rows (r TP + c) Sq, device order), concatenated in chip order; the ids as they are."""
    if per_chip:
        idx = torch.cat([ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)], dim=-2)
        idx = idx.reshape(-1, idx.shape[-1]).to(torch.int64) & 0xFFFFFFFF
    else:
        idx = row_split_to_host(mesh, t).to(torch.int64) & 0xFFFFFFFF
    return torch.where(idx >= NONE_ID, torch.full_like(idx, -1), idx).to(torch.int32)


def _cands_to_host(t: ttnn.Tensor) -> torch.Tensor:
    """The candidate pool [1, 1, Sq, n] uint32 per chip (chip (r, c) = query rows (r TP + c) Sq, device order) ->
    host [S, n] int32 in the reference's format (ascending block ids, -1 = none, last)."""
    rows = torch.cat([ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)], dim=-2)
    n = rows.shape[-1]
    ids = rows.reshape(-1, n).to(torch.int64) & 0xFFFFFFFF
    none = ids >= NONE_ID
    ids = torch.sort(torch.where(none, torch.full_like(ids, 1 << 40), ids), dim=-1).values
    return torch.where(ids >= (1 << 40), -1, ids).to(torch.int32)


# ============================================================================================= state
class DS41DeviceState:
    """Per-layer prefill state of one slot, on the device (the engram tail on the host: it depends only on the ids).

    window[i]    TtWindowCache (served 0_window_kv) of every layer
    compress[i]  TtCompressCaches (served compressed KV + index keys) of every KV-source layer
    topk[i]      {chunk start: device top-k [1, 1, S/SP, K] uint32} of every index-source layer (this chunk's readers
                 take the entry of their start; earlier entries stay for the state read-back); INDEXER_TOPK_LOCAL=on
                 (P.8): [1, 1, Sq, K], each chip's own query rows
    cands[i]     {chunk start: device candidate pool [1, 1, Sq, 2048] uint32 per chip} of the candidate source
    tail[i]      engram tail [3] int64 (host) of every engram layer
    The ``*_prefix`` dicts hold a golden prefix's integer state loaded on the host (ladder rung ``last``).

    ``slabs`` {layer: {config name: tt/served.CacheSlab}}: this slot's slabs of the serving engine's cache tensors
    (tt/runners/kv_contract.py); None = caches of its own (the ladder). ``keep_history`` False (serving): a store keeps
    only the latest chunk's top-k / pool (its readers run in the same chunk), so nothing grows with the requests."""

    def __init__(
        self,
        model: "TtDS41Model",
        max_seq: int,
        slabs: dict | None = None,
        keep_history: bool = True,
        compress: dict | None = None,
        keep: str | None = None,
    ):
        """``compress`` (DECODER_SKIP=replay128, P.31): {layer: TtCompressCaches} of another state, shared (the decoder
        tail's state reads the main state's layer-20 caches; never freed here). ``keep`` (WINDOW_KV_KEEP, P.32; None:
        the setting, snapshot128): what the window caches keep (none, the decoder tail's: nothing of their own, the
        model's working ring of each layer)."""
        cfg, mesh, tables = model.cfg, model.mesh, model.tables
        self.model, self.cfg, self.mesh, self.max_seq = model, cfg, mesh, max_seq
        self.keep_history = keep_history
        self.keep = keep = keep or window_keep()
        slabs = slabs or {}
        self.window = {
            i: TtWindowCache(
                mesh,
                tables,
                max_seq,
                slab=slabs.get(i, {}).get("0_window_kv"),
                keep=keep,
                ring=tables.shared_ring(i) if keep == "none" else None,
            )
            for i in model.layers
        }
        shared = compress or {}
        self.shared_compress = frozenset(shared)

        def mirrors(i):  # INDEX_K_SERVED=fp8_row192 (P.39): the re-index layers serving source i's index keys
            if reindex_alias():  # P.42: their table entries are source i's records; no copies
                return []
            name = config_names(cfg.ratio(i))[1]
            return [slabs.get(j, {}).get(name) for j in reindex_layers(cfg, model.layers, i)]

        self.compress = {
            i: shared[i]
            if i in shared
            else TtCompressCaches(
                mesh,
                tables,
                max_seq,
                cfg.ratio(i),
                cfg.head_dim,
                cfg.index_dim,
                slabs=slabs.get(i),
                mirrors=mirrors(i),
                layer=i,  # (P.76, INDEX_K_SOURCE=served: one decoded-key buffer per source, shared by every slot)
            )
            for i in model.layers
            if cfg.is_kv_source(i)
        }
        for b in model.blocks.values():  # the ring's gathered-key buffer per cache capacity (load time)
            if b.indexer is not None:
                b.indexer.setup(self.compress[b.kv_src].index_k)
        self.topk = {i: {} for i in model.layers if cfg.is_index_source(i)}
        self.cands = {i: {} for i in model.layers if cfg.is_cand_source(i)}
        self.topk_prefix, self.cands_prefix = {}, {}
        self.memo = ChunkMemo() if model.memo_last is not None else None  # INDEXER_GLUE=on (P.16)
        self.tail = {i: model.engram[i].new_tail() for i in model.engram}
        self.tokens = None
        self.history = None  # this slot's real token ids by position (host; the engram tail of any start)
        # DECODER_SKIP=replay128 (P.31): the decoder tail's own state (TtDS41Model.tail's window caches, top-k and
        # candidate stores, ChunkMemo; this state's layer-20 compressed caches shared), made at the first tail chunk
        self.tail_state = None
        self.cut = None  # (P.31: the start every layer's window is truncated at, TtWindowCache.truncate)
        model.state = self  # begin_chunk reads (and advances) the active slot's engram tail
        model.hold_history(self)  # P.74: the gather buffers of the sources whose attention runs in this mode

    # ------------------------------------------------------------------ per chunk (device)
    def put(self, store: dict, layer: int, start: int, t: ttnn.Tensor) -> None:
        if store is self.topk and self.memo is not None:  # a new top-k: the index list made from the old one goes
            self.memo.drop(("index", layer))
        stale = [start] if self.keep_history else list(store[layer])
        for k in stale:
            old = store[layer].pop(k, None)
            if old is not None:
                _free(old)
        store[layer][start] = t

    def note_tokens(self, tokens: torch.Tensor, start: int, end: int) -> None:
        """Host, before ``begin_chunk``: the chunk's real ids [start, end) into this slot's id history, and every
        engram layer's tail = the compressed ids of the 3 positions before ``start`` (a follow-up turn starts inside
        the slot's earlier prompt, so the tail its last chunk left is not this chunk's)."""
        self.ensure_history()[start:end] = tokens.reshape(-1)[: end - start].long()
        self.note_tail(start)

    def ensure_history(self) -> torch.Tensor:
        """This slot's id history (int64 [max_seq], made on first use)."""
        if self.history is None:
            self.history = torch.zeros(self.max_seq, dtype=torch.int64)
        return self.history

    def note_tail(self, start: int) -> None:
        """``note_tokens``' tail part (HS.3, IDS_READ_ASYNC=on: the main thread does it before the ids landed; it reads
        only the history before ``start``): every engram layer's tail = the compressed ids of the 3 positions before
        ``start``."""
        self.ensure_history()
        for i, rows in self.model.engram.items():
            t = rows.new_tail()
            last = self.history[max(0, start - t.shape[0]) : start]
            if last.numel():
                t[-last.numel() :] = rows.hasher.token_map[last]
            self.tail[i] = t

    def take_engram_tail(self, prev_ids) -> None:
        """Host, before ``begin_chunk``: every engram layer's tail from the ids the engine hands with the chunk
        (tt-d-gen's prefill_token_window: the prompt's ids at the 3 positions before the chunk's start, 0xFFFFFFFF
        where the position is below 0), compressed as ``note_tokens`` does. The served path: this slot keeps no id
        history (the engine holds the prompt), and the tail is set for every chunk, a follow-up turn's too."""
        ids = torch.as_tensor([int(i) & 0xFFFFFFFF for i in prev_ids], dtype=torch.int64)
        for i, rows in self.model.engram.items():
            t = rows.new_tail()
            n = min(int(ids.numel()), int(t.shape[0]))
            if n:
                last = ids[ids.numel() - n :]
                real = last != 0xFFFFFFFF
                tail = t[-n:]  # a view: the assignment lands in t
                tail[real] = rows.hasher.token_map[last[real]]
            self.tail[i] = t

    def get(self, store: dict, layer: int, start: int, what: str) -> ttnn.Tensor:
        t = store.get(layer, {}).get(start)
        assert t is not None, f"no device {what} of layer {layer} for the chunk at {start} (its source runs first)"
        return t

    # ------------------------------------------------------------------ harness boundary (host)
    def load_prefix(self, layer: int, tensors: dict, length: int) -> None:
        cfg = self.cfg
        self.window[layer].load_ring(tensors["window_kv"], length)
        if layer in self.compress and length:
            c = self.compress[layer]
            c.ckv.load_host(tensors["compress_kv"][: length // c.ratio], 0)
            c.index_k.load_host(tensors["index_k"][: length // c.ratio], 0)
        if layer in self.topk:
            self.topk_prefix[layer] = tensors["topk_idx"][:length].to(torch.int32).clone()
        if layer in self.cands:
            self.cands_prefix[layer] = tensors["candidates"][:length].to(torch.int32).clone()
        if layer in self.tail:
            self.tail[layer] = tensors["engram_tail"].long().clone()
        assert cfg.ratio(layer) < 2 or not length % cfg.ratio(layer), (layer, length)

    def _index_rows(self, layer: int, length: int, store: dict, prefix: dict, width: int, per_chip: bool):
        out = torch.full((length, width), -1, dtype=torch.int32)
        if layer in prefix:
            p = prefix[layer][:length]
            out[: p.shape[0]] = p
        for start, t in sorted(store[layer].items()):
            if start >= length:
                continue
            if per_chip:
                rows = _cands_to_host(t)
            else:  # INDEXER_TOPK_LOCAL=on (P.8): the chip's own rows (not gathered over TP)
                local = self.mesh.shape[TP_AXIS] > 1 and t.shape[-2] * self.mesh.shape[SP_AXIS] != self.model.chunk
                rows = _ids_to_host(t, self.mesh, per_chip=local)
            n = min(rows.shape[0], length - start)
            out[start : start + n] = rows[:n]
        return out

    def to_torch(self, layer: int, length: int) -> dict:
        cfg, out = self.cfg, {}
        for n in cfg.state_names(layer):
            if n == "window_kv":
                out[n] = self.window[layer].ring_host(length)
            elif n == "compress_kv":
                c = self.compress[layer]
                out[n] = c.ckv.to_host(length)[: length // c.ratio].float()
            elif n == "index_k":
                c = self.compress[layer]
                out[n] = c.index_k.to_host(length)[: length // c.ratio].float()
            elif n == "compress_partial":
                # every chunk start and length is a multiple of 32 (and of the ratio): no group is ever pending
                # (serving_contract.md "Compressor state"; reference _compressor leaves zeros)
                r = cfg.ratio(layer)
                out[n] = torch.zeros(2, r, cfg.head_dim)
            elif n == "topk_idx":
                out[n] = self._index_rows(layer, length, self.topk, self.topk_prefix, cfg.index_topk, False)
            elif n == "candidates":
                out[n] = self._index_rows(layer, length, self.cands, self.cands_prefix, cfg.cand_topk_blocks, True)
            elif n == "engram_tail":
                self.model.wait_engram()  # (HS.3: IDS_READ_ASYNC=on writes the tail in the engram chain)
                out[n] = self.tail[layer].clone()
        return out

    def served(self, layer: int, length: int) -> dict:
        """{config name: natural-order rows of positions [0, ceil32(length))} (tests/bringup/contract/parts.py)."""
        out = {"0_window_kv": self.window[layer].to_host(length)}
        if layer in self.compress:
            out.update({n: t.to_host(length) for n, t in self.compress[layer].by_config().items()})
        return out

    def load_served(self, layer: int, tensors: dict, length: int) -> None:
        self.window[layer].load_host(tensors["0_window_kv"][:length], 0)
        if layer in self.compress:
            for n, t in self.compress[layer].by_config().items():
                if n in tensors:
                    t.load_host(tensors[n][: length // t.ratio], 0)

    def load_tokens(self, ids: torch.Tensor) -> None:
        """A migrated prefix's ids: the engram tail of every engram layer = the compressed ids of the last 3."""
        self.tokens = ids.reshape(-1).long()
        if self.history is None:
            self.history = torch.zeros(self.max_seq, dtype=torch.int64)
        self.history[: self.tokens.numel()] = self.tokens
        self.engram_where = "host"
        for i, rows in self.model.engram.items():
            t = rows.new_tail()
            last = self.tokens[-t.shape[0] :]
            if last.numel():
                t[-last.numel() :] = rows.hasher.token_map[last]
            self.tail[i] = t

    def window_bytes(self) -> int:
        """WINDOW_KV_KEEP (P.32): window KV bytes a chip this slot keeps (its decoder tail's caches included)."""
        own = sum(c.served_bytes() for c in self.window.values())
        return own + (self.tail_state.window_bytes() if self.tail_state is not None else 0)

    def formats(self) -> dict:
        out = {"0_window_kv": ttnn.bfloat16}
        for c in self.compress.values():
            out.update({n: ttnn.bfloat16 for n in c.names})
            if c.index_k.fp8:  # INDEX_K_SERVED=fp8_row192 (P.39): e4m3 values (+ an fp32 scale a 192-byte row)
                out[c.names[1]] = ttnn.fp8_e4m3
        return out

    def free(self) -> None:
        if self.memo is not None:
            self.memo.clear()
        if self.tail_state is not None:  # (DECODER_SKIP=replay128: the tail's state, its shared caches left alone)
            self.tail_state.free()
            self.tail_state = None
        mine = [c for i, c in self.compress.items() if i not in self.shared_compress]
        for c in [*self.window.values(), *mine]:
            c.free()
        for store in (self.topk, self.cands):
            for d in store.values():
                for t in d.values():
                    _free(t)
        self.window, self.compress, self.topk, self.cands = {}, {}, {}, {}
        if self.model.state is self:
            self.model.state = None


# ============================================================================================= block
class TtDS41Block:
    """One decoder layer on the device: run_block over the reference's graph, every step a validated module."""

    def __init__(self, model: "TtDS41Model", layer: int, part: str = "full"):
        """``part`` (DL.1, SERVING_LOAD=prefill): "full" = the whole layer; "kv" = only the KV head DECODER_SKIP=decode
        runs (KV_STEPS: attn_hc, attn_norm, the compressor; kv_only / kv_only_packed): no q_a / kv projection, indexer,
        attention, ffn_hc / ffn_norm or MoE weights are loaded, and running the whole layer raises."""
        from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import block_steps

        assert part in ("full", "kv"), part
        cfg, mesh, ck, i = model.cfg, model.mesh, model.ck, layer
        self.model, self.cfg, self.mesh, self.layer = model, cfg, mesh, i
        self.part = part
        set_load_layer(i)  # (DENSE_WEIGHTS=bfp8: the per-matrix log names the layer)
        self.steps = block_steps(cfg, i)
        # DECODER_SKIP=replay128 (P.31): a block of the decoder tail (TtDS41Model.tail, the tail chunk's geometry): its
        # KV source's compressed caches are the main model's (written over the whole chunk by its kv_only), so it has
        # no compressor; its MoE shares the main block's routed experts (MoELayer.at); its indexer scores keys the main
        # chunk's geometry laid out (key_rows)
        tail_of = getattr(model, "tail_of", None)
        r = cfg.ratio(i)
        self.kv_src, self.idx_src = cfg.kv_source_of(i), cfg.index_source_of(i)
        rope = model.rope(r)
        p = f"layers.{i}."
        # OWN_ROWS (P.23): the residual / mHC streams on the chip's own S/(SP TP) rows, whole hidden; mHC, norms,
        # residuals. MHC_FUSED (P.14): hc + collapse in one program, residuals emit the next hc row
        self.attn_hc = build_hc(mesh, ck, cfg, i, "attn_hc", rows=True)
        # POST_COLLAPSE=on (P.34): those residuals also emit that hc step's hc and collapsed y (no mhc_pre there)
        self.post_collapse = model.post_collapse
        if part == "kv":
            self._kv_head(rope, r)
            return
        self.ffn_hc = build_hc(mesh, ck, cfg, i, "ffn_hc", rows=True)
        # ATTN_SP32 (P.10): attn_norm, q_a, kv, compressor and the indexer gates on the chip's own S/(SP TP) rows
        # with whole hidden rows; the attention projections already run there (ATTN_SP32_PROJ, P.9)
        # NORM_GEMM_DTYPE=on (P.21): q_norm writes wq_b's bfloat8_b input (one rounding from fp32 DEST, fork option
        # pack_precise, the softmax scale in its gamma) when the attention alone reads q_resid; with an indexer, q_norm
        # writes bf16 + the indexer's bfp8 q_resid (bfp8_twin). The chip-rows path only (ATTN_SP32). attn_norm stays
        # bf16 + q_a's typecast: a bfp8 attn_norm takes the fork's split program, whose LOCAL mode runs one core a row
        # tile (5 for 160 rows): +2.3 ms of device a chunk vs the default program + typecast (P.21 measure, p51200).
        readers = {}
        for st in self.steps:
            for n in st.inputs:
                readers.setdefault(n, set()).add(st.name)
        self.norm_gemm = settings.get("NORM_GEMM_DTYPE") == "on" and settings.get("GEMM_INPUTS") == "bfp8"
        qr_bfp8 = self.norm_gemm and readers.get("q_resid", set()) <= {"attention"}
        qr_twin = self.norm_gemm and readers.get("q_resid", set()) == {"attention", "indexer"}
        self.attn_norm = build_norm(mesh, ck, cfg, i, "attn_norm", rows=True)
        # OWN_ROWS (P.23): a local norm of the chip's own whole rows (the MoE's owner rows)
        self.ffn_norm = build_norm(mesh, ck, cfg, i, "ffn_norm", gather=False, rows=True)
        self.attn_res = build_residual(cfg)
        self.ffn_res = build_residual(cfg, step="ffn_residual")
        # NORM_IN_MHC=on (P.35): the pass that writes an hc step's collapsed y (POST_COLLAPSE) writes its norm (whole
        # bf16 rows only); the norm step then hands it on (ctx.extra["attn_normed"] / ["ffn_normed"])
        for hc, norm in ((self.attn_hc, self.attn_norm), (self.ffn_hc, self.ffn_norm)):
            hc.norm = None
            if getattr(model, "norm_in_mhc", False) and not norm.split and norm.out_dtype == ttnn.bfloat16:
                hc.norm = norm
        # attention input: one fused [wq_a | wkv] projection for q_a and kv
        proj = TtAttnInProj(mesh, attn_in_weights(ck, cfg, i), full_rows=True)
        q_scale = float(cfg.head_dim) ** -0.5  # (the attention's softmax scale, TtWindowAttention.scale)
        self.q_a = TtQa(
            mesh,
            proj,
            ck.weight(p + "attn.q_norm.weight", torch.float32),
            cfg.eps,
            gamma_scale=q_scale if qr_bfp8 else 1.0,
            dtype=ttnn.bfloat8_b if qr_bfp8 else None,
        )
        self.q_a.twin = qr_twin and self.q_a.norm.out_dtype == ttnn.bfloat16
        kv_norm = ck.weight(p + "attn.kv_norm.weight", torch.float32)
        self.kv = TtWindowKv(mesh, proj, kv_norm, cfg.eps, rope, cfg.rope_dim)
        self.compressor = None
        if cfg.is_kv_source(i) and tail_of is None:
            self.compressor = TtCompressor(
                mesh, compressor_weights(ck, i), cfg, r, model.compress_rope(r), model.tables, full_rows=True
            )
        self.indexer = None
        if cfg.is_index_source(i):
            self.indexer = build_indexer(mesh, ck, cfg, i, model.max_seq, model.chunk, rope=rope, full_rows=True)
            self.indexer.local = topk_local()  # INDEXER_TOPK_LOCAL=on (P.8): no TP gather of the top-k
            if tail_of is not None:  # (P.31: the served index keys are in the main chunk's block-cyclic layout)
                self.indexer.key_rows = tail_of.chunk // tail_of.sp
        w = attention_weights(ck, i)
        if r:
            self.attention = TtSparseAttention(mesh, cfg, w, rope, model.tables, model.sparse_tables())
        else:
            self.attention = TtWindowAttention(mesh, cfg, w, rope, model.tables)
        self.attention.keep_rows = True  # OWN_ROWS (P.23): attn_out stays on the chip's rows (no exit all_to_all)
        if qr_bfp8:
            assert self.attention.scale == q_scale, (self.attention.scale, q_scale)
            self.attention.q_prescaled = True
        # engram
        self.engram_kv = self.engram_add = None
        if cfg.is_engram(i):
            self.engram_kv = build_engram_kv(mesh, ck, cfg, i, own_rows=True)
            self.engram_add = build_engram_add(mesh, ck, cfg, i, rows=model.rows, own_rows=True)
        # MoE
        self.moe_block = None
        if tail_of is not None:  # (P.31: the main block's MoE layer at the tail chunk, its weights shared)
            self.moe_block = tail_of.blocks[i].moe_block.at_chunk(model.chunk)
        else:  # (the MoE block, tt/moe_block_v2_adapter.py: one MoEBlock call in the experts step)
            from .moe_block_v2_adapter import build_moe_block_v2_layer

            self.moe_block = build_moe_block_v2_layer(
                mesh, ck, cfg, i, model.chunk, cache_dir=model.weight_cache, own_rows=True
            )
        self.router = self.experts = self.shared = None
        # FFN_FEED=on (P.36): ffn_hc's pass (attn_residual's mhc_post) also writes the head's input on the TP peers
        # (the main block's OWN_ROWS path; the carried block and the block's own forward fall back to the all-to-all)
        self.ffn_hc.feed = None
        if (
            getattr(model, "ffn_feed", None)
            and self.ffn_hc.norm is not None
            and hasattr(self.moe_block, "can_feed")
            and self.moe_block.can_feed()
        ):
            self.moe_block.feed_buffer()  # (allocated at load: no buffer born inside a forward, DS41-146)
            self.ffn_hc.feed = self._ffn_feed_kwargs
        self.fns = self._fns()
        # boundaries freed after their last reader (never "in": the caller owns it; never "out")
        last = {}
        for s in self.steps:
            for name in s.inputs:
                last[name] = s.name
        self.dead = {
            s.name: [n for n in dict.fromkeys(s.inputs) if last[n] == s.name and n != "in"] for s in self.steps
        }
        self._protect = _NO_IDS  # (LEAN_PY=on, P.66: the caller's tensor ids during a call)

    def _kv_head(self, rope, r: int) -> None:
        """DL.1 (part "kv"): the modules of KV_STEPS only, built as the full layer builds them (attn_norm, its
        NORM_IN_MHC hand-off to attn_hc, the compressor); every other module None (its weights never loaded)."""
        model, cfg, mesh, ck, i = self.model, self.cfg, self.mesh, self.model.ck, self.layer
        assert cfg.is_kv_source(i) and not cfg.is_engram(i), f"layer {i}: a KV head needs a KV source, no engram"
        assert getattr(model, "tail_of", None) is None, "the decoder tail never loads a KV head"
        self.attn_norm = build_norm(mesh, ck, cfg, i, "attn_norm", rows=True)
        self.attn_hc.norm = None
        norm = self.attn_norm
        if getattr(model, "norm_in_mhc", False) and not norm.split and norm.out_dtype == ttnn.bfloat16:
            self.attn_hc.norm = norm
        self.compressor = TtCompressor(
            mesh, compressor_weights(ck, i), cfg, r, model.compress_rope(r), model.tables, full_rows=True
        )
        self.ffn_hc = self.ffn_norm = self.attn_res = self.ffn_res = None
        self.q_a = self.kv = self.indexer = self.attention = None
        self.engram_kv = self.engram_add = self.moe_block = None
        self.router = self.experts = self.shared = None
        self.norm_gemm = False
        self.fns = self._fns()
        last = {}
        for s in self.steps:
            for name in s.inputs:
                last[name] = s.name
        self.dead = {
            s.name: [n for n in dict.fromkeys(s.inputs) if last[n] == s.name and n != "in"] for s in self.steps
        }
        self._protect = _NO_IDS

    def _ffn_feed_kwargs(self) -> dict:
        """FFN_FEED=on (P.36): mhc_post's feed arguments for this layer's ffn_hc pass."""
        return dict(
            feed_output=self.moe_block.feed_buffer(),
            feed_semaphores=self.model.ffn_feed,
            feed_num_links=ffn_feed.links(),
            feed_cluster_axis=TP_AXIS,
            feed_ports_beyond=ffn_feed.ports_beyond(),  # PM.1 (FFN_FEED_PORTS)
        )

    # ------------------------------------------------------------------ steps
    def _fns(self) -> dict:
        cfg, i = self.cfg, self.layer

        def engram_rows(ctx):
            return self.model.take_engram_rows(i)

        def engram_kv(ctx, rows):
            return self.engram_kv(rows)

        def engram_add(ctx, x, kv):
            # MHC_FUSED=on: the add's mhc_post pass also emits this layer's attn_hc partial row (P.14)
            s, pre, row = self.engram_add.add(x.streams, kv, x.pre, hc=self.attn_hc, collapse=self.post_collapse)
            return DevH(s, pre, stats=(i, row) if row is not None else None)

        def attn_norm(ctx, x):
            if ctx.extra.pop("attn_normed", False):  # NORM_IN_MHC=on (P.35): attn_hc's pass wrote the norm
                return x
            return self.attn_norm(x)

        def q_a(ctx, x):
            y, p = self.q_a.with_proj(x)
            ctx.extra["attn_proj"] = p
            return y

        def kv(ctx, x):
            p = ctx.extra.pop("attn_proj")
            out = self.kv.from_proj(p, ctx.start)
            dealloc(p)
            return out

        def compressor(ctx, x):
            if self.compressor is None:  # (P.31, the decoder tail: the main model's kv_only wrote the chunk's groups)
                return Keep()
            lo = self.model.write_from(ctx.start)  # DECODER_SKIP=decode (P.51): no history row below it is written
            if lo >= ctx.extra["end"]:  # (an encoder replay chunk: its groups are the cached ones, read as they are)
                return Keep()
            # (COMPRESSOR_FUSED=on, KC.1: end / write_from give the rows the op's records keep; ckv is FusedRecords)
            ckv, k = self.compressor(x, ctx.start, end=ctx.extra["end"], write_from=lo)
            self.compressor.write(ckv, k, ctx.start, ctx.extra["end"], ctx.state.compress[i], write_from=lo)
            ckv.free() if isinstance(ckv, FusedRecords) else dealloc(ckv)
            dealloc(k)
            return Keep()  # the chunk's rows live in the served caches the indexer and the attention read

        def indexer(ctx, x, qr, *compressed):
            st, start = ctx.state, ctx.start
            # NORM_GEMM_DTYPE=on (P.21): q_norm's bfloat8_b q_resid, wq_b's input as is
            self.indexer.qr_twin = self.q_a.twin_out if self.q_a.twin else None
            cache = st.compress[self.kv_src].index_k
            self.indexer.share(st.memo, self.kv_src)  # INDEXER_GLUE=on: the tiled keys once per (source, chunk)
            if isinstance(self.indexer, TtReindexer):
                cands = st.get(st.cands, cfg.cand_source, start, "candidate pool")
                top = self.indexer(x, qr, start, cache, cands)
            elif isinstance(self.indexer, TtCandidateIndexer):
                top, cands = self.indexer.forward(x, qr, start, cache)
                st.put(st.cands, i, start, cands)
            else:
                top = self.indexer(x, qr, start, cache)
            st.put(st.topk, i, start, top)
            return Keep(top)

        def attention(ctx, qr, kvt, *rest):
            st, start, end = ctx.state, ctx.start, ctx.extra["end"]
            if not cfg.ratio(i):
                return self.attention(qr, kvt, start, end, st.window[i])
            if self.idx_src == i:
                top = rest[-1].value
            else:
                top = st.get(st.topk, self.idx_src, start, "top-k")
            ckv = st.compress[self.kv_src].ckv
            if st.memo is not None:  # INDEXER_GLUE=on (P.16): the source's history / index list once per chunk
                return self.attention(
                    qr, kvt, start, end, st.window[i], ckv, top, memo=st.memo, sources=(self.kv_src, self.idx_src)
                )
            return self.attention(qr, kvt, start, end, st.window[i], ckv, top)

        def ffn_norm(ctx, x):
            if ctx.extra.pop("ffn_normed", False):  # NORM_IN_MHC=on (P.35): ffn_hc's pass wrote the norm
                return x
            return self.ffn_norm(x)

        # the MoE block (tt/moe_block_v2_adapter.py): the step names stay; the experts step runs the whole MoE layer
        # (router, routed + shared experts, the TP exchange) and its output is moe_add's: [S/SP, H/TP], ffn_residual's
        # y. router / shared_expert do no work, moe_add hands the block's output on.
        def router(ctx, x):
            return Keep()

        def experts(ctx, x, routing):
            # PB.4 (PACKED_MOE=on): a packed chunk's pad rows out of the dispatch (packed_device.MoEPadSpan)
            pk = ctx.extra.get("packed")
            span = None if pk is None else pk.moe_span
            kw = {} if span is None else {"span": span}
            if self.model.image_mask is not None:
                kw["image_mask"] = self.model.image_mask
            if ctx.extra.pop("ffn_fed", False):  # FFN_FEED=on (P.36): attn_residual's pass wrote the head's x
                return self.moe_block(x, fed=True, **kw)
            return self.moe_block(x, **kw)

        def shared_expert(ctx, x):
            return Keep()

        def moe_add(ctx, a, b):
            return a

        # MHC_FUSED (P.14): the hc steps compute their coefficients and collapse the streams with the given pre
        # in one program (tt/mhc.py:TtHcMixes.fused); the collapse steps hand that output on. attn_hc collapses x
        # with the pending pre (the previous ffn_hc's whole mixes), ffn_hc h_mid with attn_hc's mixes (DS41-3).
        def attn_hc(ctx, x):
            row = x.take_stats(i)
            normed = isinstance(row, tuple) and self.attn_hc.norm is not None  # NORM_IN_MHC=on (P.35)
            if isinstance(row, tuple):  # POST_COLLAPSE=on (P.34): the previous residual's pass made them
                hc, y = row
            else:
                hc, y = self.attn_hc.fused(x.streams, x.pre, row=row)
            ctx.extra["attn_in"] = y
            ctx.extra["attn_normed"] = normed
            ctx.extra["attn_mix"] = hc  # ffn_hc's collapse pre (freed by the block after ffn_collapse)
            return hc

        def attn_collapse(ctx, x):
            return ctx.extra.pop("attn_in")

        def attn_residual(ctx, x, mix, y):
            out, row = self.attn_res.fused(x.streams, mix, y, self.ffn_hc, collapse=self.post_collapse)
            if row is not None:
                ctx.extra["ffn_row"] = row
            return out

        def ffn_hc(ctx, h):
            row = ctx.extra.pop("ffn_row", None)
            normed = isinstance(row, tuple) and self.ffn_hc.norm is not None  # NORM_IN_MHC=on (P.35)
            if isinstance(row, tuple):  # POST_COLLAPSE=on (P.34): attn_residual's pass made them
                hc, y = row
            else:
                hc, y = self.ffn_hc.fused(h, ctx.extra["attn_mix"], row=row)
            ctx.extra["ffn_in"] = y
            ctx.extra["ffn_normed"] = normed
            ctx.extra["ffn_fed"] = normed and self.ffn_hc.fed  # FFN_FEED=on (P.36): the head's input is written
            self.ffn_hc.fed = False
            return hc

        def ffn_collapse(ctx, h, mix):
            ctx.extra.pop("attn_mix", None)
            return ctx.extra.pop("ffn_in")

        def ffn_residual(ctx, h, mix, y):
            nxt = self.model.next_hc(i)
            out, row = self.ffn_res.fused(
                h, mix, y, nxt.attn_hc if nxt is not None else None, collapse=self.post_collapse
            )
            return DevH(out, mix, stats=(nxt.layer, row) if row is not None else None)

        table = dict(
            engram_rows=engram_rows,
            engram_kv=engram_kv,
            engram_add=engram_add,
            attn_hc=attn_hc,
            attn_collapse=attn_collapse,
            attn_norm=attn_norm,
            q_a=q_a,
            kv=kv,
            compressor=compressor,
            indexer=indexer,
            attention=attention,
            attn_residual=attn_residual,
            ffn_hc=ffn_hc,
            ffn_collapse=ffn_collapse,
            ffn_norm=ffn_norm,
            router=router,
            experts=experts,
            shared_expert=shared_expert,
            moe_add=moe_add,
            ffn_residual=ffn_residual,
        )
        missing = [s.name for s in self.steps if s.name not in table]
        assert not missing, f"layer {i}: no device step for {missing}"
        return {s.name: table[s.name] for s in self.steps}

    KV_STEPS = ("attn_hc", "attn_collapse", "attn_norm", "compressor")

    def kv_only(self, h: DevH, start: int, state: DS41DeviceState, end: int | None = None) -> Skipped:
        """DECODER_SKIP=exact (P.30), a chunk that is not the request's last: only the layer's KV projection, the
        steps its compressor needs (attn_hc, attn_collapse, attn_norm, compressor: the compressed KV and index keys
        the later layers read, written into the served caches as in the full block), the same modules and the same
        ctx; nothing else of the layer runs (no window KV, indexer, attention, MoE). Does not consume ``h``."""
        assert self.compressor is not None and not self.cfg.is_engram(self.layer), self.layer
        rows = h.streams.shape[-2] * self.mesh.shape[SP_AXIS] * self.mesh.shape[TP_AXIS]
        assert rows == self.model.chunk, f"chunk of {rows} rows; the model was built for {self.model.chunk}"
        end = start + rows if end is None else int(end)
        if self.model.write_from(start) >= end:  # DECODER_SKIP=decode (P.51): a chunk wholly below global_write_start
            return SKIPPED  # (the KV head writes nothing there, so it does not run)
        ctx = Ctx(self.layer, start, rows, state, extra={"end": end})
        held = h.tensors()  # (as __call__: the wrappers alive until the call returns, FIX.5)
        protect = {id(t) for t in held}
        steps = [s for s in self.steps if s.name in self.KV_STEPS]
        assert [s.name for s in steps] == list(self.KV_STEPS), [s.name for s in steps]
        last = {}
        for s in steps:
            for n in s.inputs:
                last[n] = s.name
        from models.demos.common.bringup.testing import profiler

        env = {"in": h}
        for s in steps:
            profiler.signpost(s.name)  # (run_block's sections)
            env[s.output] = self.fns[s.name](ctx, *[env[n] for n in s.inputs])
            keep = protect | {id(t) for t in _tensors(env[s.output])}
            for n in dict.fromkeys(s.inputs):
                if last[n] == s.name and n != "in":
                    _free(env.pop(n), keep)
        for n, v in env.items():  # outputs no kept step reads (attn_hc's mixes): freed here
            if n != "in":
                _free(v, protect)
        ctx.extra.clear()  # (MHC_FUSED: attn_hc's mixes, freed above with its output)
        del held
        return SKIPPED

    def __call__(self, h: DevH, start: int, state: DS41DeviceState, end: int | None = None) -> DevH:
        if self.part != "full":  # DL.1: SERVING_LOAD=prefill loaded only this layer's KV head
            self.model.require_full(self.layer)
        rows = h.streams.shape[-2] * self.mesh.shape[SP_AXIS] * self.mesh.shape[TP_AXIS]
        assert rows == self.model.chunk, f"chunk of {rows} rows; the model was built for {self.model.chunk}"
        end = start + rows if end is None else int(end)
        ctx = Ctx(self.layer, start, rows, state, extra={"end": end})
        # the caller's input (an engram layer's x shares its pre). ``held`` keeps those wrappers alive until the call
        # returns: attn_hc takes the stats row out of h (take_stats) and frees it, and once its wrapper died CPython
        # could hand its id to a new tensor, which _free would then skip (a deallocate fewer, at random: FIX.5)
        held = h.tensors()
        protect = {id(t) for t in held}
        # LEAN_PY (P.66): the step wrappers built once (_lean_overrides)
        self._protect = protect
        try:
            out = run_block(self.steps, _no_cpu, ctx, h, overrides=self._lean_overrides())
        finally:
            self._protect = _NO_IDS
        del held
        if state.memo is not None:  # INDEXER_GLUE=on (P.16): slots whose last reader of the chunk was this layer
            for slot in self.model.memo_last.get(self.layer, ()):
                state.memo.drop(slot)
        return out

    # ------------------------------------------------------------------ PACKED=on (PB.3)
    def packed(self, h: DevH, pk) -> DevH:
        """PB.3 (PACKED=on): this layer over a packed chunk (tt/packed_device.PackedChunk): every token-wise step once
        over all rows (the same step functions and freeing as __call__'s LEAN_PY path), the attention steps (q_a, kv,
        compressor, indexer, attention) once per segment at q_a's place (PackedChunk.attention), their output handed
        to attn_residual as attn_out."""
        if self.part != "full":  # DL.1: SERVING_LOAD=prefill loaded only this layer's KV head
            self.model.require_full(self.layer)
        rows = h.streams.shape[-2] * self.mesh.shape[SP_AXIS] * self.mesh.shape[TP_AXIS]
        assert rows == self.model.chunk, f"chunk of {rows} rows; the model was built for {self.model.chunk}"
        r0 = pk.segs[0]
        ctx = Ctx(self.layer, r0.start, rows, r0.state, extra={"end": r0.run_end, "packed": pk})
        held = h.tensors()
        self._protect = {id(t) for t in held}
        try:
            out = run_block(self.steps, _no_cpu, ctx, h, overrides=self._packed_overrides())
        finally:
            self._protect = _NO_IDS
        del held
        return out

    def _packed_overrides(self) -> dict:
        """PB.3: the LEAN_PY step wrappers (each frees its dead inputs) over the packed step functions."""
        ov = self.__dict__.get("_packed_ov")
        if ov is not None:
            return ov
        fns = dict(self.fns)

        def attn(ctx, x):  # (q_a's place: every segment's attention steps; the rest of them pass)
            ctx.extra["packed_out"] = ctx.extra["packed"].attention(self, x)
            return Keep()

        def passed(ctx, *args):
            return Keep()

        def out(ctx, *args):
            return ctx.extra.pop("packed_out")

        fns.update(q_a=attn, kv=passed, compressor=passed, indexer=passed, attention=out)
        saved, saved_ov = self.fns, self.__dict__.pop("_lean_ov", None)
        self.fns = fns
        try:
            ov = self._lean_overrides()
        finally:
            self.fns = saved
            self.__dict__.pop("_lean_ov", None)
            if saved_ov is not None:
                self._lean_ov = saved_ov
        self._packed_ov = ov
        return ov

    def kv_only_packed(self, h: DevH, pk) -> Skipped:
        """PB.3: kv_only over a packed chunk: attn_hc, attn_collapse, attn_norm once over all rows, the compressor per
        segment (PackedChunk.compress_only). Does not consume ``h``."""
        assert self.compressor is not None and not self.cfg.is_engram(self.layer), self.layer
        rows = h.streams.shape[-2] * self.mesh.shape[SP_AXIS] * self.mesh.shape[TP_AXIS]
        assert rows == self.model.chunk, (rows, self.model.chunk)
        r0 = pk.segs[0]
        ctx = Ctx(self.layer, r0.start, rows, r0.state, extra={"end": r0.run_end})
        held = h.tensors()
        protect = {id(t) for t in held}
        steps = [s for s in self.steps if s.name in self.KV_STEPS[:3]]
        from models.demos.common.bringup.testing import profiler

        env = {"in": h}
        for s in steps:
            profiler.signpost(s.name)
            env[s.output] = self.fns[s.name](ctx, *[env[n] for n in s.inputs])
        profiler.signpost("compressor")
        x = env["attn_norm"]
        pk.compress_only(self, x)
        for n, v in env.items():
            if n != "in":
                _free(v, protect)
        ctx.extra.clear()
        del held
        return SKIPPED

    def _lean_overrides(self) -> dict:
        """LEAN_PY=on (P.66): the block's step wrappers, made once per layer. Each frees the same boundaries as
        __call__'s per-call ``wrap`` (its inputs whose last reader it is, ``self.dead``), protecting the caller's
        tensors (``self._protect``, set for the call) and the step's own output; a step with nothing to free returns
        its output with no set built."""
        ov = self.__dict__.get("_lean_ov")
        if ov is not None:
            return ov
        layer = self

        def wrap(step, fn):
            idx = []
            for n in self.dead[step.name]:
                idx.append(step.inputs.index(n))  # (the first position of the name: dict(zip()) kept the same object)
            idx = tuple(idx)
            if not idx:
                return fn

            def run(c, *args):
                out = fn(c, *args)
                if type(out) is Keep or out is None:
                    keep = layer._protect
                else:
                    keep = layer._protect | {id(t) for t in _tensors(out)}
                for j in idx:
                    _free(args[j], keep)
                return out

            return run

        ov = self._lean_ov = {s.name: wrap(s, self.fns[s.name]) for s in self.steps}
        return ov


class _Blocks(dict):
    """{layer: TtDS41Block} of the loaded blocks. DL.1: a layer SERVING_LOAD=prefill left out has none; indexing it
    raises (TtDS41Model.require_full), ``get`` returns None and iteration sees only the loaded blocks."""

    def __init__(self, model: "TtDS41Model"):
        super().__init__()
        self._model = model

    def __missing__(self, layer):
        self._model.require_full(layer)
        raise KeyError(layer)


# ============================================================================================= model
class TtDS41Model:
    """The device modules of the requested layers plus the embedding and the final norm, and the load-time tables
    they share. ``layers``: sorted layer ids (a reader layer's sources must be among them)."""

    def __init__(
        self,
        mesh,
        model_path: str,
        layers,
        max_seq: int,
        chunk: int,
        lm_head: bool = False,
        hasher=None,
        weight_cache=None,
        tail_of: "TtDS41Model | None" = None,
    ):
        """``tail_of`` (DECODER_SKIP=replay128, P.31): this model is the decoder tail of that model (its decoder layers
        at the tail chunk; ``build_tail``): no embedding, no decoder skip of its own."""
        from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config
        from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint, EngramTable

        from .engram import engram_hasher

        t0 = time.time()
        # HOST_GLUE=on (P.21): every switch read once here, settings.get serves these values (no environment read
        # per call); off: thawed, every get reads the environment (a new model's load always re-reads them)
        settings.thaw()
        if settings.get("HOST_GLUE") == "on":
            settings.snapshot()
        self.mesh, self.path = mesh, str(model_path)
        init_caps(mesh)  # FIX.15 (MAX_WORKER_CORES): the mesh's core cap for every op of the model
        self.weight_cache = weight_cache  # the routed experts' laid-out weight cache (tt/experts.py:expert_cache_dir)
        self.cfg = cfg = Config.from_dir(self.path)
        self.ck = ck = Checkpoint(self.path)
        self.layers = sorted(layers)
        self.tail_of = tail_of
        self.max_seq, self.chunk = int(max_seq), int(chunk)
        self.sp, self.tp = mesh.shape[SP_AXIS], mesh.shape[TP_AXIS]
        assert self.chunk % (32 * self.sp * self.tp) == 0, (self.chunk, tuple(mesh.shape))
        from . import packed_device as _pd

        _pd.CHIP_ROWS[0] = self.chunk // (self.sp * self.tp)  # PB.9G: chip-aligned lanes' rows a chip (as_run_desc)
        # OWN_ROWS (P.23): the streams on each chip's own S/(SP TP) rows, whole hidden
        self.rows = self.chunk // (self.sp * self.tp)  # the streams' rows a chip
        # POST_COLLAPSE=on (P.34): the fork's collapse of the bf16 streams' whole rows (OWN_ROWS), the SFPU Sinkhorn
        self.post_collapse = settings.get("POST_COLLAPSE") == "on"
        # NORM_IN_MHC=on (P.35): those passes also normalize the collapsed y (the norm's weight and eps; tt/mhc.py)
        self.norm_in_mhc = self.post_collapse and settings.get("NORM_IN_MHC") == "on"
        ccl.configure()  # GLUE_FOLD=on (P.19): tt/ccl.py:dealloc through the binding
        for i in self.layers:
            missing = [j for j in cfg.sources(i) if j not in self.layers]
            assert not missing, f"layer {i} reads the state of layers {missing}, which are not loaded"
        ccl.setup(mesh)  # CCL_IMPL=fabric: the fabric collectives' semaphores and plans, once at load (agent rule 5)
        # FFN_FEED=on (P.36): the attn_residual pass writes the MoE head's input on the TP peers (mhc_post feed_output;
        # tt/ffn_feed.py): needs NORM_IN_MHC's pass, the block MoE and a TP group; its global semaphores made here,
        # before the MoE blocks place their persistent L1. The layers that cannot take it run the TP all-to-all.
        self.ffn_feed = None
        if self.norm_in_mhc and self.tp >= 2:
            self.ffn_feed = ffn_feed.prepare(mesh)
        self.tables = WindowTables(mesh, self.chunk)
        self._rope, self._crope, self._sparse = {}, {}, None
        self.state = None
        # engram (host input): hasher + memory-mapped tables, rows sent in begin_chunk
        self.engram = {}
        if any(cfg.is_engram(i) for i in self.layers):
            hasher = hasher or engram_hasher(self.path, cfg)
            self.engram = {
                i: TtEngramRows(mesh, hasher, EngramTable(ck, i), i) for i in self.layers if cfg.is_engram(i)
            }
        self._engram_dev = {}
        # ENGRAM_ASYNC=on (P.6): one worker thread fills the engram rows begin_chunk allocated, layer by layer, while
        # the main thread dispatches; take_engram_rows waits for its layer's job. engram_times: per layer the last
        # chunk's host ms (hash, lookup / pack, wrap, upload on the worker; wait = what the main thread still waited)
        self._engram_jobs = {}
        self._ids_pending = None  # HS.3 (IDS_READ_ASYNC=on): the chunk's tt/ids_read.PendingIds (its C++ chain)
        self._engram_pool = None
        if self.engram:  # (ENGRAM_ASYNC=on, its only value since CU.1)
            from concurrent.futures import ThreadPoolExecutor

            self._engram_pool = ThreadPoolExecutor(1, thread_name_prefix="engram-async")
        self.engram_times = {}
        from . import host_clamp

        host_clamp.ensure()  # UC.1 (HOST_UCLAMP): uclamp_min on every thread of the process (load; again per chunk)
        from . import worker_repin

        worker_repin.ensure()  # WR.1 (HOST_WORKER_REPIN): pinned workers off foreign busy-polled CPUs (load)
        # HOST_HIDE=on (P.78; with ENGRAM_ASYNC=on): every engram layer's job hashes in numba and gathers on
        # HOST_HIDE_THREADS threads (the device idles for the first one after layer 0); every later engram layer's job is held
        # (_engram_pending) until the main thread has launched HOST_HIDE_DEFER layers past the first engram layer, so
        # its gather and upload no longer stall the dispatch of the layers right after the wait
        self._host_hide = self._engram_pool is not None  # (HOST_HIDE=True, its only value since CU.1)
        self._hide_threads = int(settings.get("HOST_HIDE_THREADS"))
        self._hide_defer = int(settings.get("HOST_HIDE_DEFER"))
        self._engram_pending = {}
        self._hide_trigger = None
        # ... and every engram layer's rows go up sharded over TP (each chip its own 1 / TP share: 1 / TP of the
        # replicated upload's bytes on CQ 0) and are gathered over TP on the device into a load-time buffer per layer
        self._engram_full = {}
        if self._host_hide:
            if self.mesh.shape[TP_AXIS] > 1 and all(r.format == "bfp8" for r in self.engram.values()):
                for i, r in self.engram.items():
                    t = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 1, self.chunk // self.mesh.shape[SP_AXIS], r.width]),
                        ttnn.bfloat8_b,
                        ttnn.TILE_LAYOUT,
                        mesh,
                        DRAM,
                    )
                    ccl.pin(mesh, t)  # (persistent: the block's freeing skips it)
                    self._engram_full[i] = t
        # HISTORY_GATHER_HIDE=on (P.75): the chunk's start until prefetch_history ran (begin_chunk -> take_engram_rows)
        self._hide = (
            settings.get("HISTORY_GATHER_HIDE") == "on"
            and settings.get("STATIC_TABLES") == "off"
            and settings.get("HISTORY_GATHER") == "rows"
        )
        self._pf_start = None
        self._sg_start = None  # GS.1 (SINGLE_GATHER_ENGINE): the single chunk's start until its first executed layer
        self.image_spans, self.image_mask, self._splice_now = [], None, False  # (set_images)
        self._image_splice = self._image_mask_buf = None  # (made at the first chunk with images)
        self._packed = None  # PB.3 (PACKED=on): the running packed chunk (tt/packed_device.PackedChunk), else None
        self._kpf_start = None  # P.76 (INDEX_K_SOURCE=served): the chunk's start until prefetch_index_keys ran
        # embedding: [V, H/TP] bf16 ROW_MAJOR per chip (the chip's hidden columns), replicated over SP
        if tail_of is not None:  # (P.31: the decoder tail takes its input from the main model's layers)
            self.vocab, self.embed_w = tail_of.vocab, None
        else:
            emb = ck.get("embed.weight")
            assert emb.dtype == torch.bfloat16, emb.dtype  # the device copy is then exact
            self.vocab = emb.shape[0]
            self.embed_w = from_torch(
                emb.contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 1)),
            )
            del emb
        # layer 0's pending pre: one-hot on stream 0 (reference first_block_input), [S/SP, 4] fp32, cloned per chunk
        # (MHC_FUSED=on: [S/SP, 24], the width of the mixes the boundary carries; only columns 0..3 are read)
        rows = self.rows
        self.pre_w = NG
        pre0 = torch.zeros(1, 1, self.chunk, self.pre_w)
        pre0[..., 0] = 1.0
        self.pre0 = self._rows_to_device(pre0.reshape(self.chunk, self.pre_w))
        assert self.pre0.shape[-2] == rows, (self.pre0.shape, rows)
        self.final_collapse = TtHcCollapse(n=cfg.hc)  # MHC_FUSED=on: mhc_pre(coefficients_given=True)
        # BF16_ACTIVATIONS=on (P.20): the final norm writes bf16 (the GPU code's RMSNorm .to(dtype))
        self.final_norm_mod = TtDistributedRmsNorm(
            mesh, ck.weight("norm.weight", torch.float32), cfg.eps, split=False, dtype=act_dtype()
        )  # (OWN_ROWS: the chip's own whole rows, a local norm)
        self.head_w = ck.weight("head.weight", torch.float32) if lm_head else None
        # DL.1 (SERVING_LOAD, OWNER 2026-12-16): a prefill load (DECODER_SKIP=decode) leaves out what decode-mode prefill
        # never runs: no block for the decoder layers (20-39) but the KV sources' KV head (layer 20, part "kv")
        self.serving_load = "full" if tail_of is not None else serving_load()
        self.left_out = frozenset()
        parts = {i: "full" for i in self.layers}
        if self.serving_load == "prefill":
            dec = [i for i in self.layers if cfg.cand_source >= 0 and i >= cfg.cand_source]
            for i in dec:
                if cfg.is_kv_source(i):
                    parts[i] = "kv"
                else:
                    del parts[i]
            self.left_out = frozenset(i for i in self.layers if parts.get(i) != "full")
        self.blocks = _Blocks(self)
        # one pinned upload window over every layer's routed experts: the first layer's raises tt-metal's pinned-memory
        # limit, the staging is reused across layers, and leaving this (also on an error) unpins and frees it and
        # restores the limit (tt/experts.py pinned_upload)
        with pinned_upload(mesh):
            for i, part in parts.items():
                self.blocks[i] = TtDS41Block(self, i, part=part)
        # DECODER_SKIP=exact (P.30): the decoder = the loaded layers from the candidate source (20) on; on a chunk the
        # caller marks not the last (begin_chunk(.., last=False)) its KV sources (20) run only their KV projection
        # (TtDS41Block.kv_only) and the rest is skipped; every decoder layer's window cache notes the skipped positions
        self.decoder, self.kv_only = [], frozenset()
        self._skip = False  # this chunk skips the decoder (set per chunk by begin_chunk)
        self.warming = False  # runtime.compile: its junk chunks may start where no carry is kept
        self._snap = True  # WINDOW_KV_KEEP=snapshot128 (P.42): this chunk rewrites the served window snapshots
        self._last = False  # P.43: the caller marked this chunk the request's last (begin_chunk(.., last=True))
        self._req = 0  # P.43: the start of the running request when this chunk is its first (0 or a replay start)
        # DECODER_SKIP=decode (P.51): the first position of this chunk whose history-cache rows are written (the
        # engine's global_write_start, never below the chunk's start); None = the chunk's start (every row written)
        self._write_from = None
        mode = settings.get("DECODER_SKIP")
        # (WINDOW_KV_KEEP=ring | none, P.32: begin_chunk truncates a window whose carry is not kept under exact /
        # replay128 and refuses the chunk under off; the decoder tail model never decides it)
        self.skip_mode = mode if tail_of is None else "off"
        self.loaded_skip = self.skip_mode  # (FIX.28: use_decoder_skip on a model loaded with off)
        if mode in ("exact", "replay128", "decode") and tail_of is None:
            self._build_decoder()
        self._decoder_set = frozenset(self.decoder)
        # DECODER_SKIP=replay128 (P.31, DeepSeek-V4.1-Flash's SWA Bounded Replay, n_win 128): one code path with exact
        # but the tail length. The caller's two numbers: replay_rows = how far a request's first chunk on a cached
        # prefix starts before its new tokens (exact 0: the prefix's caches are complete, its last chunk ran every
        # layer; replay128 the window, 128, replayed with every window truncated there: ``begin_chunk(.., replay=True)``);
        # last_rows = the rows a request's last chunk must hold (exact 20 x 127 + 128 -> 2688: the decoder's receptive
        # field over skipped chunks, P.30; replay128 0: no pull-back). The last chunk (``last=True``) under replay128
        # runs the decoder only on its last <= 128 rows, as a chunk of its own: the tail model (``build_tail``: the
        # decoder layers at tail_chunk = 32 SP TP rows, 1024 on 8x4, so the rows sit on mesh row 0 and nothing pads
        # them to 32 rows on 32 chips; at least the indexer's top-k keys), its windows truncated to the tail
        self.replay = mode == "replay128" and bool(self.decoder)
        self.replay_rows = self.last_rows = 0
        if self.decoder:
            w = cfg.window
            self.replay_rows = w if self.replay else 0
            self.last_rows = 0 if self.replay else -(-(len(self.decoder) * (w - 1) + w) // 32) * 32
        self.tail, self.tail_chunk, self._tail_mode, self._tail_at = None, 0, False, None
        self.tail_load_seconds = 0.0
        if self.replay:
            unit = 32 * self.sp * self.tp  # one tile row a chip
            keys = max(
                [
                    cfg.index_topk * max(1, cfg.ratio(cfg.kv_source_of(i)))
                    for i in self.decoder
                    if cfg.is_index_source(i)
                ]
                + [unit]
            )  # (TtIndexer: a chunk scores at least top-k keys)
            self.tail_chunk = -(-keys // unit) * unit
            assert cfg.window <= self.tail_chunk <= self.chunk, (cfg.window, self.tail_chunk, self.chunk)
        # INDEXER_GLUE (P.16): the shared tensors of a chunk (tt/sparse_attention.ChunkMemo) and the last loaded
        # layer that reads each: {layer: [slots dropped after it]}
        last = {}
        for i in self.layers:
            if cfg.ratio(i):
                last[("comp", cfg.kv_source_of(i))] = i
                last[("index", cfg.index_source_of(i))] = i
            if cfg.is_index_source(i):
                last[("keys", cfg.kv_source_of(i))] = i
        self.memo_last = {}
        for slot, i in last.items():
            self.memo_last.setdefault(i, []).append(slot)
        host_alloc.reserve_sites(self)  # HOST_ALLOC=on (P.15): the in-step gathers' outputs, at load time (DS41-146)
        host_alloc.reserve_forks(self)  # FORK_OUT_BUFFERS=on (P.16): the forks' in-layer outputs, at load time
        self.load_seconds = time.time() - t0

    def _rows_to_device(self, x: torch.Tensor) -> ttnn.Tensor:
        """Host [S, W] -> the boundary's row layout: own rows (OWN_ROWS), fp32 (harness / load)."""
        return own_rows_to_device(self.mesh, x)

    def next_hc(self, i: int):
        """MHC_FUSED=on: the block whose attn_hc reads layer i's output streams as they are (the next layer, loaded
        and consecutive, without an engram add first), else None (then nothing is emitted for it)."""
        b = self.blocks.get(i + 1)
        if b is None or self.cfg.is_engram(i + 1):
            return None
        return b

    # ------------------------------------------------------------------ load-time shared tables
    def rope(self, ratio: int) -> RopeTable:
        key = bool(ratio)
        if key not in self._rope:
            probe = next(i for i in range(self.cfg.n_layers) if bool(self.cfg.ratio(i)) == key)
            self._rope[key] = RopeTable(self.mesh, rope_freqs(self.cfg, probe), self.max_seq)
        return self._rope[key]

    def compress_rope(self, ratio: int) -> CompressRope:
        if ratio not in self._crope:
            probe = next(i for i in range(self.cfg.n_layers) if self.cfg.ratio(i) == ratio)
            self._crope[ratio] = CompressRope(self.mesh, rope_freqs(self.cfg, probe), self.max_seq, ratio)
        return self._crope[ratio]

    def sparse_tables(self) -> SparseIndexTables:
        if self._sparse is None:
            self._sparse = SparseIndexTables(self.mesh, self.tables, self.cfg.index_topk)
        return self._sparse

    # ------------------------------------------------------------------ DECODER_SKIP=replay128 (P.31): the tail
    def build_tail(self) -> "TtDS41Model | None":
        """The decoder tail (load time; made at the first tail chunk when not before): the decoder layers as a model of
        their own at ``tail_chunk`` rows (its window tables, rope rows, attention / indexer / norm weights; the MoE's
        routed experts shared with this model's, MoELayer.at), the load-time input buffers its first layer reads (the
        chips' own rows, zero but where the tail's rows land), and the fabric sends that fill them (tt/tail_send.py)."""
        if self.tail is not None or not self.replay:
            return self.tail
        from .tail_send import TailSend

        t0 = time.time()
        from .compressor import history_only

        assert (
            history_only()
        ), "DECODER_SKIP=replay128: the shared table is history only (CKV_FORMAT / WINDOW_KV_FORMAT)"
        tail = TtDS41Model(
            self.mesh,
            self.path,
            self.decoder,
            self.max_seq + self.tail_chunk,  # (its rope rows: a tail chunk may run past the prompt's end)
            self.tail_chunk,
            lm_head=False,
            weight_cache=self.weight_cache,
            tail_of=self,
        )
        width = HC * self.cfg.dim
        sdt = stream_dtype()
        bufs, sends = [], []
        for w, dt in ((width, sdt), (self.pre_w, ttnn.float32)):
            t = from_torch(
                torch.zeros(1, 1, tail.rows, w),
                dtype=dt,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ccl.pin(self.mesh, t)  # (the block never frees its input; dealloc skips it)
            bufs.append(t)
            sends.append(TailSend(self.mesh, self.rows, tail.rows, w, dt))
        self._tail_in, self._tail_send = tuple(bufs), tuple(sends)
        self.tail = tail
        self.tail_load_seconds = time.time() - t0
        return tail

    def tail_state(self, state: DS41DeviceState) -> DS41DeviceState:
        """The decoder tail's state of ``state``'s slot (made once): its own window caches, top-k / candidate stores and
        ChunkMemo; ``state``'s compressed caches of the tail's KV sources shared (written by kv_only over the chunk)."""
        if state.tail_state is None:
            tail = self.build_tail()
            shared = {i: state.compress[i] for i in tail.layers if i in state.compress}
            # (P.32: the tail's windows are truncated at every tail chunk, never carried: the tail model's working
            # rings, nothing of the slot's own)
            keep = "none"
            state.tail_state = DS41DeviceState(
                tail, state.max_seq, compress=shared, keep_history=state.keep_history, keep=keep
            )
            self.state = state  # (the tail state's constructor made itself the tail model's active state only)
        return state.tail_state

    def _to_tail(self, h: DevH, a: int, n: int) -> TailH:
        """Rows [a, a + n) of this chunk's block boundary (the chips' own rows) -> the tail's input (its load-time
        buffers: rows [0, n) of the tail chunk, chip q its rows [q Rt, (q + 1) Rt)); the stats row is not carried (the
        tail's attn_hc computes its own)."""
        for src, dst, send in zip((h.streams, h.pre), self._tail_in, self._tail_send):
            send(src, dst, a, n)
        return TailH(self._tail_in[0], self._tail_in[1])

    # ------------------------------------------------------------------ per chunk
    def new_state(
        self, max_seq: int, slabs: dict | None = None, keep_history: bool = True, keep: str | None = None
    ) -> DS41DeviceState:
        return DS41DeviceState(self, max_seq, slabs=slabs, keep_history=keep_history, keep=keep)

    def set_images(self, images, start: int, end: int) -> None:
        """This chunk's images (tt/image_tokens.ChunkImages; None: none), before embed. Holds until the next call."""
        from .image_tokens import ImageSplice, clip_spans

        spans = clip_spans(images.refs, start, end) if images is not None else []
        self.mask_images(spans, start)
        self._splice_now = bool(spans)
        if spans:
            if self._image_splice is None:
                self._image_splice = ImageSplice(self.mesh, self.cfg.dim, self.chunk)
            self._image_splice.stage(images.refs, images.rows_of, start, end)

    def mask_images(self, spans, start: int) -> None:
        """The chunk's image positions for the router (image_mask, None without any)."""
        from .image_tokens import ImageMask

        self.image_spans, self.image_mask = spans, None
        if spans:
            if self._image_mask_buf is None:
                self._image_mask_buf = ImageMask(self.mesh, self.chunk)
            self.image_mask = self._image_mask_buf.write(spans, start)

    def begin_chunk(
        self,
        tokens: torch.Tensor,
        start: int,
        last: bool | None = None,
        replay: bool = False,
        write_start: int | None = None,
        engram: bool = True,
        ids_notes: list | None = None,
        setup: dict | None = None,
    ) -> None:
        """``setup`` (HS.4, HOST_SETUP_CPP=on, ``tokens`` a PendingIds made without its map): {"valid": the chunk's
        computed rows, "prev": the engine's prev_token_ids or None (then the slot's id history gives the tails and
        takes the chunk's ids)}: the tails, the history note, the map and the chain in one C++ call (_setup_plan)
        instead of take_engram_tail / note_tail and _chain_plan.
        ``ids_notes`` (HS.3, IDS_READ_ASYNC=on, ``tokens`` a tt/ids_read.PendingIds): the slots' id-history writes
        (state, ids offset, rows, start) the engram chain does once the ids landed (note_tokens' id part).
        ``engram`` (PB.3, PACKED=on): False = begin_packed's per-segment call (the engram rows of the whole packed
        chunk are begun once after, _begin_engram_packed). The host input of every engram layer: hash the chunk's ids (pad past actual_end skipped, DS41-26) with the
        active slot's tail, look the rows up (memory-mapped) and send them to the device once. Also empties the
        active slot's ChunkMemo (INDEXER_GLUE=on, P.16; FIX.5): every run of a chunk builds its shared tensors
        itself, even when a slot's last reader layer is not loaded or not run (a re-run of the same start would hit
        it otherwise, and the unread slot would hold its device memory).
        ``last`` (P.30): whether this chunk is the request's last (the caller knows; the model never infers it).
        None (the default: not told, the framework harness / the engine) and, under exact, True run every layer;
        False under DECODER_SKIP=exact / replay128 skips the decoder (``layer``); True under replay128 (P.31) runs the
        decoder only on the chunk's last <= 128 rows (the tail model, its windows truncated to them). Ignored when
        DECODER_SKIP=off.
        ``replay`` (P.31): the chunk starts a request on a cached prefix, ``replay_rows`` before its new tokens (the
        caller pulls back). Under replay128 every layer's window is truncated at ``start`` (the carry masked: start
        class 0); under exact nothing changes (the pull-back recomputes exactly from the complete caches).
        ``write_start`` (P.51, DECODER_SKIP=decode only: the engine's global_write_start; None = ``start``): positions
        below it are an encoder replay: no history-cache row (compressed KV, index keys, layer 20's caches) below it is
        written, layer 20's KV head does not run on a chunk wholly below it, and the chunk is a replay (every window
        truncated at ``start``, as ``replay``) when it starts below it."""
        from . import host_clamp, worker_repin
        from .ids_read import PendingIds

        host_clamp.ensure()  # UC.1 (HOST_UCLAMP, call-time): a compare unless the value changed
        worker_repin.ensure()  # WR.1 (HOST_WORKER_REPIN, call-time): a compare unless the value changed
        plan = None
        if engram and self.engram and isinstance(tokens, PendingIds):
            # HS.3 (IDS_READ_ASYNC=on): the chain starts before the setup below (its plan is host only; the device rows
            # are allocated after the setup, where the off path allocates them). The previous chunk's jobs first: they
            # write this slot's tails.
            self.wait_engram()
            if setup is not None:  # HS.4: one C++ call (the tails from the engine's window or the slot's history)
                st, prev = self.state, setup.get("prev")
                assert st is not None, "HOST_SETUP_CPP: the chunk's slot state (model.state)"
                v = int(setup["valid"])
                mode, note = ("window", 0) if prev is not None else ("history", 1)
                item = (0, 0, v, -1, mode, st, int(start), prev, note, 0)
                plan = self._setup_plan(tokens, [item], single=True, src_geo=(0, int(start), v))
            else:
                plan = self._chain_plan(tokens, [(0, 0, None, self.state, start)], ids_notes or (), single=True)
        if engram and self._packed is not None:  # (PB.3: a single-request chunk after a packed one)
            self.end_packed()
        g = int(start) if write_start is None else int(write_start)
        if g > start:
            if not self.takes_replay():
                raise ValueError(
                    f"global_write_start {g} > the chunk's start {start} (an encoder replay) needs DECODER_SKIP=decode / fill / exact / replay128 "
                    f"(this model: {self.skip_mode})"
                )
            assert g % 32 == 0, f"global_write_start {g} must be 32-aligned (a kv block)"
            replay = True  # (DeepSeek's Encoder SWA Bounded Replay: every window truncated at the replay start)
        self._write_from = g if g > start else None
        self._skip = bool(self.decoder) and last is False and self.skip_mode != "off"
        if (
            engram and getattr(self, "left_out", None) and not self._skip
        ):  # DL.1: a single-request chunk that would run the decoder
            self.require_full(min(self.left_out), f"begin_chunk(last={last!r}) under DECODER_SKIP={self.skip_mode}")
        # WINDOW_KV_KEEP=snapshot128 (P.42): every chunk not marked not-last rewrites the served window snapshots;
        # DECODER_SKIP=decode (P.51): every chunk (the encoder's windows are decode's handoff; the decoder's never run)
        self._snap = last is not False or self.skip_mode == "decode"
        self._last = last is True
        if start == 0 or replay:  # (P.43: the request starts here, the clamp of last_start)
            self._req = int(start)
        self._tail_mode = self.replay and last is True
        self._tail_at = None
        st = self.state
        if self._tail_mode:
            self.build_tail()
        if st is not None:  # the window rings' policy (P.32, host only; CU.1: WINDOW_KV_KEEP=full's arm removed)
            self._window_policy(st, start, replay)
        if st is not None and st.memo is not None:
            st.memo.clear()
        # HISTORY_GATHER_HIDE=on (P.75): the sources' history gathers wait for the first engram layer's host rows
        self._pf_start = int(start) if self._hide else None
        # SINGLE_GATHER_ENGINE (GS.1): the previous chunk's engine slots drained first; this chunk's engine (if it
        # takes the sources' history sends) begins at its first executed layer (_layer), in place of prefetch_history
        single_gather.finish()
        self._sg_start = int(start) if self._hide else None
        history_gather.new_chunk()  # FIX.39: no prefetch marker of an earlier chunk survives (outside writes)
        # INDEX_K_SOURCE=served (P.76): nothing decoded before this chunk is trusted; the index sources' served history
        # is decoded at the first engram wait (prefetch_index_keys)
        index_keys.new_chunk()
        self._kpf_start = int(start)
        if not engram:  # (PB.3: begin_packed's per-segment fields only)
            return
        if not self.engram:
            return
        if plan is None:
            self.wait_engram()  # a job of the last chunk whose layer did not run: done before its tensor is freed
        assert tokens is not None, "begin_chunk needs the chunk's host ids (the engram hash)"
        assert self._engram_pool is not None  # (ENGRAM_ASYNC=on: CU.1 removed the synchronous loop)
        if plan is not None:
            return self._begin_engram_chain(plan, start)
        return self._begin_engram_async(tokens, start)

    def _window_policy(self, st: DS41DeviceState, start: int, replay: bool) -> None:
        """The window rings (WINDOW_KV_KEEP=snapshot128 / the tail's none; P.32), before the chunk at ``start`` (host only): every layer whose window this
        chunk reads (the decoder's not on a skipped chunk nor on replay128's last chunk, whose tail has windows of its
        own) needs its carry [start - 128, start) kept (TtWindowCache.carry_ready). When it is not (another request's
        prefix, a resume older than the ring, a pulled-back chunk; under none every follow-up): DECODER_SKIP=exact /
        replay128 truncate the window at ``start`` (start class 0: the rows before it never read; the caller pulled back,
        exact >= last_rows, replay128 replay_rows) and off refuses the chunk (ValueError), except on a slot that never
        held a window row (fresh: its window starts here, as the timing harnesses run; ``origin`` keeps that start, and a
        chunk at or before it restarts the window there, DS41-208: the harness's re-run of the same chunk on a fresh
        state, whose carry rows no request ever wrote into this slot). ``replay`` (P.31, a request on a cached prefix):
        replay128 and none truncate at ``start`` whatever is kept; exact keeps what the ring holds."""
        reads = {i for i in st.window if not (i in self._decoder_set and (self._skip or self._tail_mode))}
        cut, refused = {}, []
        for i, c in st.window.items():
            want = None
            if not c.history:
                c.origin = start
            if start > 0 and i in reads:
                if replay and (self.replay or self.takes_replay() or st.keep == "none"):
                    want = start
                elif not c.carry_ready(start):
                    if not self.warming and self.skip_mode in ("off", "fill") and c.history and not (c.origin is not None and start <= c.origin):
                        refused.append(i)
                    want = start
            cut[i] = want
        if refused:
            c = st.window[refused[0]]
            held = sorted(p for p in c.ring.pos if p is not None)
            raise ValueError(
                f"WINDOW_KV_KEEP={st.keep}, DECODER_SKIP={self.skip_mode}: the chunk at {start} needs the window rows "
                f"[{max(0, start - self.cfg.window)}, {start}) of layers {refused}, which are not kept (layer "
                f"{refused[0]} keeps positions {held[:1] and [held[0], held[-1] + 32]}, last write ending at "
                f"{c.ring.end}); refused rather than computed without them: start where the carry is kept, or run "
                "DECODER_SKIP=exact (pull back >= 2688 tokens) / replay128 (replay 128)"
            )
        for i, c in st.window.items():
            c.truncate(cut[i])
        st.cut = start if any(v is not None for v in cut.values()) else None

    # ------------------------------------------------------------------ SKIP_TAIL_START (P.43)
    def takes_replay(self) -> bool:
        """A chunk may start below the engine's global_write_start (an encoder replay)."""
        return self.skip_mode in ("decode", "fill", "exact", "replay128")

    def chunk_last(self, start: int, end: int, request_end: int, first: bool) -> bool | None:
        """DECODER_SKIP=exact / replay128: begin_chunk's ``last`` for the chunk [start, end) of a request whose prefill
        stops at ``request_end``; ``first``: the request's first chunk. A chunk that ends past last_start(request_end)
        holds rows the last window depends on, so it runs the decoder too (None: every layer). replay128's tail needs
        its rows in the last chunk, so a shorter last chunk runs every layer on the carry of the one before it."""
        start, end, request_end = int(start), int(end), int(request_end)
        if end < request_end:
            return None if end > self.last_start(request_end) else False
        fits = start <= self.last_start(request_end, start if first else 0)
        return True if fits or self.skip_mode == "exact" else None

    def write_from(self, start: int) -> int:
        """DECODER_SKIP=decode (P.51): the first position of the chunk at ``start`` whose history-cache rows are written
        (begin_chunk's write_start when above ``start``, else ``start``)."""
        return int(start) if self._write_from is None else max(int(start), self._write_from)

    def tail_from_cap(self) -> bool:
        """SKIP_TAIL_START=cap (P.43): the last chunk's start and replay128's tail placed relative to decode's cap."""
        return settings.get("SKIP_TAIL_START") == "cap"

    def exact_rows(self) -> int:
        """DECODER_SKIP=exact: the rows past a last chunk's start the decoder needs before it is exact (P.30: 20 x
        127 + 128 = 2668 with 20 decoder layers, window 128: the last row of a 128-row window exact)."""
        w = self.cfg.window
        return len(self.decoder) * (w - 1) + w

    def last_start(self, end: int, request_start: int = 0) -> int:
        """The latest start (32-aligned) of a request's last chunk ending at ``end`` under DECODER_SKIP and
        SKIP_TAIL_START (P.43): the caller (runner / adapter / harness) starts the chunk there or earlier, ending the
        chunk before it at that start. cap = snapshot_cap(end) (decode's cap, KV_BLOCK_SIZE):
            exact      cap: min(end - last_rows (2688), cap - exact_rows (2668)); end (P.30): end - 2688
            replay128  cap: min(end - 128, cap - 128) (the tail's start); end (P.31): no limit (end - 1)
            off        no limit
        clamped at ``request_start`` (0, or a replay start: a request has no earlier rows to start at) and 0."""
        end = int(end)
        lim = end - 1
        if self.decoder and self.skip_mode != "off":
            w, cap = self.cfg.window, snapshot_cap(end)
            if self.skip_mode == "exact":
                lim = (
                    min(end - self.last_rows, cap - self.exact_rows()) if self.tail_from_cap() else end - self.last_rows
                )
            elif self.skip_mode == "replay128" and self.tail_from_cap():
                lim = min(end - w, cap - w)
        return max(int(request_start), 0, lim // 32 * 32)

    def tail_start(self, start: int, end: int) -> int:
        """DECODER_SKIP=replay128 (P.31): where the decoder tail of the last chunk [start, end) starts. SKIP_TAIL_START=
        cap (P.43): min(ceil32(end - 128), cap - 128) (the tail holds decode's snapshot rows [cap - 128, cap));
        end: ceil32(end - 128) (the last <= 128 rows). Clamped at ``start``."""
        w = self.cfg.window
        dec = -(-(int(end) - w) // 32) * 32
        if self.tail_from_cap():
            dec = min(dec, (snapshot_cap(end) - w) // 32 * 32)
        return max(int(start), dec)

    def _check_last_start(self, start: int, end: int, state: DS41DeviceState) -> None:
        """SKIP_TAIL_START=cap (P.43), the request's last chunk [start, end) at its first decoder layer: refuse (ValueError,
        before any decoder work) a start past last_start(end) whose decoder rows before it were not computed (exact: a
        decoder window's carry masked, skipped or truncated; replay128: always, but at the request's own start), so
        decode's snapshot rows [cap - 128, cap) would be inexact or missing. The model never pulls back by itself."""
        if not (self._last and self.tail_from_cap() and self.decoder and self.skip_mode in ("exact", "replay128")):
            return
        lim = self.last_start(end, self._req if start == self._req else 0)
        if start <= lim:
            return
        if self.skip_mode == "exact" and not any(state.window[i].carry_masked(start) for i in self.decoder):
            return  # (the decoder's rows before start are there: nothing to be exact from)
        cap = snapshot_cap(end)
        raise ValueError(
            f"DECODER_SKIP={self.skip_mode}, SKIP_TAIL_START=cap: the request's last chunk [{start}, {end}) starts after "
            f"{lim} = last_start({end}) (cap {cap}: decode's window snapshot [{cap - self.cfg.window}, {cap}) "
            + (
                f"is exact only from start + {self.exact_rows() - self.cfg.window}"
                if self.skip_mode == "exact"
                else "must lie in the decoder tail, which starts at or after the chunk's start"
            )
            + "); the caller starts the last chunk at or before TtDS41Model.last_start(end) (P.43)"
        )

    def _build_decoder(self) -> None:
        """DECODER_SKIP (P.30 / P.31 / P.51): the decoder layers (the loaded layers from the candidate source, 20, on)
        and their KV sources (kv_only); host lists only, nothing on the device depends on them."""
        cfg = self.cfg
        self.decoder = [i for i in self.layers if cfg.cand_source >= 0 and i >= cfg.cand_source]
        self.kv_only = frozenset(i for i in self.decoder if cfg.is_kv_source(i))
        bad = [i for i in self.decoder if cfg.is_engram(i) or (cfg.is_kv_source(i) and i != cfg.cand_source)]
        assert not bad, f"DECODER_SKIP=exact: decoder layers {bad} are engram / extra KV-source layers"
        enc = [i for i in self.layers if i not in self.decoder]
        assert all(j < cfg.cand_source or j in self.kv_only for i in enc for j in cfg.sources(i)), enc
        self._decoder_set = frozenset(self.decoder)

    def history_sources(self) -> set:
        """P.74 (STATIC_TABLES=off): the KV sources whose compressed history some attention gathers in this
        DECODER_SKIP mode: every loaded compressed layer's source, but under decode none whose readers are all
        decoder layers (their attention never runs: only the KV source's kv_only head; layer 20)."""
        cfg = self.cfg
        skipped = self._decoder_set if self.skip_mode == "decode" else frozenset()
        return {cfg.kv_source_of(i) for i in self.layers if cfg.ratio(i) and i not in skipped}

    def hold_history(self, state=None) -> None:
        """P.74: the state's (default the active one's) compressed caches hold the shared history-gather buffer
        exactly when their source is gathered in this mode (tt/history_gather.py; load / state build / mode switch,
        never per chunk). Shared caches (the decoder tail's) belong to the state that made them."""
        state = self.state if state is None else state
        if state is None or self.tail_of is not None:
            return
        need = self.history_sources()
        for i, c in state.compress.items():
            if i not in state.shared_compress:
                c.ckv.hold_history(i in need, i)  # (P.75, HISTORY_GATHER_HIDE=on: a buffer per source layer)

    def require_full(self, layer: int, what: str | None = None) -> None:
        """DL.1: raise when a layer this SERVING_LOAD=prefill load left out (or loaded only as its KV head) is asked to
        run in full: never a silent load or fallback."""
        if layer not in getattr(self, "left_out", ()):  # (a model stub of a host-only test has no such field)
            return
        held = "only its KV head" if layer in self.blocks else "no weights"
        raise RuntimeError(
            f"{what or f'layer {layer}'}: this model was loaded with SERVING_LOAD=prefill (DECODER_SKIP=decode's serving "
            f"load: layers {sorted(self.left_out)} left out; layer {layer} holds {held}), so it cannot run decoder layers "
            "in full (DECODER_SKIP off / exact / replay128, or a chunk not marked not-last). Load the model with "
            f"{settings.env_name('SERVING_LOAD')}=full for the full model"
        )

    def use_decoder_skip(self, mode: str) -> None:
        """Tests only (tests/bringup/test_window_ring.py, P.32; tests/test_decoder_skip_decode.py, P.51; FIX.28: the
        gate tests test_determinism, test_contract, test_adapter_acks): run a model loaded with a DECODER_SKIP other
        than off as exact, decode or off (and as replay128 when loaded with it: its decoder tail built) (host only:
        the same decoder layers, the numbers ``replay_rows`` / ``last_rows`` of the value; off: no chunk skips the
        decoder, every window carry must be kept). A model loaded with off (the shipped default, FIX.28) takes exact
        or decode too: decode's load-time difference is host lists only (``_build_decoder``), so the decoder lists are
        built here, and ``use_decoder_skip("off")`` drops them again: the model is then exactly as loaded (the off
        path, no decoder bookkeeping). The serving runtime reads ``skip_mode``, so its chunks follow the value too."""
        assert mode in ("off", "exact", "replay128", "decode"), mode
        if mode != "decode" and self.left_out:  # DL.1: those modes run the layers this load left out
            self.require_full(min(self.left_out), f"use_decoder_skip({mode!r})")
        assert mode != "replay128" or self.tail_chunk, "replay128 needs a model loaded with DECODER_SKIP=replay128"
        if self.loaded_skip == "off":
            assert self.tail_of is None, "use_decoder_skip: not on the decoder tail model"
            if mode == "off":  # (exactly as loaded: __init__'s values with DECODER_SKIP=off)
                self.decoder, self.kv_only, self._decoder_set = [], frozenset(), frozenset()
                self.skip_mode, self.replay, self.replay_rows, self.last_rows = "off", False, 0, 0
                self.hold_history()  # (P.74: the active state's gather buffers for this mode)
                return
            if not self.decoder:
                self._build_decoder()
        assert self.decoder, "use_decoder_skip needs a model loaded with DECODER_SKIP=exact / replay128 / decode"
        self.skip_mode = mode
        self.replay = mode == "replay128"
        w = self.cfg.window
        self.replay_rows = w if self.replay else 0
        self.last_rows = 0 if self.replay else -(-(len(self.decoder) * (w - 1) + w) // 32) * 32
        self.hold_history()  # (P.74: the active state's gather buffers for this mode)

    def _begin_engram_async(self, tokens: torch.Tensor, start: int) -> None:
        """ENGRAM_ASYNC=on: on this thread only the new tails (3 ids a layer) and the device rows' allocation (the
        order the off path allocates in); the hash, lookup, pack and upload go to the worker, layer order."""
        st = self.state
        ids = tokens.reshape(-1).clone()  # (the caller may reuse its tensor while the worker reads it)
        first = None
        for i, rows in self.engram.items():
            tail = rows.new_tail() if start == 0 or st is None else st.tail[i]
            tail = tail.long().clone()
            new_tail = rows.next_tail(ids, tail)
            if st is not None:
                st.tail[i] = new_tail
            _free(self._engram_dev.pop(i, None))
            if not self._host_hide:
                dev = rows.allocate(ids.numel())
                self._engram_dev[i] = dev
                self._engram_jobs[i] = self._engram_pool.submit(rows.fill, dev, ids, tail, None, new_tail)
                continue
            # HOST_HIDE=on (P.78): the first engram layer's job now (numba / C++ hash, HOST_HIDE_THREADS), the later ones
            # (likewise) once the main thread leads the device (_submit_pending)
            th = self._hide_threads
            if i in self._engram_full:  # (the TP-sharded rows, gathered in take_engram_rows)
                # EH.1 ENGRAM_SINGLE_PIECES=on: in uploads below the pinned-write threshold, as the glued path
                dev = rows.allocate_tp(ids.numel(), rows.upload_pieces(ids.numel(), single=True))
                job = (rows.fill_tp, dev, ids, tail, None, new_tail, th)
            else:
                dev = rows.allocate(ids.numel())
                job = (rows.fill, dev, ids, tail, None, new_tail, th, True)
            self._engram_dev[i] = dev
            if first is None:
                first = i
                self._engram_jobs[i] = self._engram_pool.submit(*job)
            else:
                self._engram_pending[i] = job
        self._hide_trigger = None if first is None else first + self._hide_defer

    def _chain_plan(self, pending, items: list, hist_notes, single: bool) -> dict:
        """HS.3 (IDS_READ_ASYNC=on), main thread, before the chunk's setup: the C++ chain's host-only plan, then its
        start (tt/ids_read.PendingIds.start). ``items``: per request of the chunk (key, ids offset, valid (None: up to
        the first id outside the vocabulary, the single chunk's pad), slot state or None, start); ``hist_notes``: the
        slots' id-history writes (state, ids offset, rows, start). Per engram layer and item: the tail before (the
        slot's, a fresh one at start 0) and a new tensor the chain writes the tail it leaves into (the slot's tail from
        now on). The first engram layer's rows (the resident table, TP-sharded rows) are staged by the chain into the
        staging of its upload pieces (``single``: upload_pieces(single=True), the single chunk's; else the packed
        chunk's). -> the plan _begin_engram_chain / _begin_engram_glued consume."""
        n = pending.numel()
        ids = pending.nat  # (written by the chain; read only by the jobs queued after the chain's)
        tails, by, first = [], {}, None
        for i, rows in self.engram.items():
            first = i if first is None else first
            for key, off, valid, st, start in items:
                v = n if valid is None else int(valid)
                old = (rows.new_tail() if start == 0 or st is None else st.tail[i]).long().clone().contiguous()
                new = torch.empty(rows.hasher.tail_len, dtype=torch.int64)
                tails.append((off, n - off if valid is None else v, valid, old, new))
                if st is not None:
                    st.tail[i] = new
                by[(i, key)] = (old, new)
        hist = [(st.ensure_history(), start, off, k) for st, off, k, start in hist_notes]
        plan = {"pending": pending, "ids": ids, "tails": by, "first": first, "host": None, "pieces": None}
        layer_job = None
        if items and first is not None and first in self._engram_full and self.engram[first]._packed is not None:
            rows = self.engram[first]
            p = rows.upload_pieces(n, single=single)
            host, tiles = rows.chain_stage(n, p)
            segs = []
            for key, off, valid, st, start in items:
                v = n - off if valid is None else int(valid)
                if v:
                    segs.append((ids[off : off + v], v, valid, by[(first, key)][0], None, off))
            layer_job = (segs, tiles, n, rows.packed)
            plan.update(host=host, pieces=p)
        self._ids_pending = pending
        pending.start(
            hist,
            tails,
            None if first is None else self.engram[first].hasher,
            first,
            layer_job,
            self._hide_threads,
            keep=[] if layer_job is None else [layer_job],
        )
        return plan

    def _setup_plan(self, pending, items: list, single: bool, src_geo: tuple) -> dict:
        """HS.4 (HOST_SETUP_CPP=on), main thread, before the chunk's setup: _chain_plan (and the tails / history notes /
        un-shuffle map the callers made before it in Python: take_engram_tail, note_tail, adapter._pending_ids,
        packed_device._nat_from_rows) in ONE C++ call for every item (tt/ids_read.PendingIds.start_setup ->
        tt/csrc/engram_host.cpp chunk_setup). ``items``: per request of the chunk (key, nat offset, rows, valid (-1:
        up to the first id outside the vocabulary), tail mode ("fresh", "window": ``prev`` the engine's ids before the
        start, "history": the slot's ids before the start, "carried": the slot's tail), slot state, start, prev,
        history note (1: the chunk's ids into the slot's history at start), engine offset of its first row).
        Every engram layer's tail before is the same compressed ids (one token map; carried: each layer's own tail)
        and the slot takes the tail the chain writes, as _chain_plan. -> the same plan (_begin_engram_chain /
        _begin_engram_glued consume it)."""
        import numpy as np

        from .engram_host_cpp import ITEM_W, MODE

        n = pending.numel()
        layers = list(self.engram)
        first = layers[0]
        rows0 = self.engram[first]
        assert all(self.engram[i].hasher.token_map is rows0.hasher.token_map for i in layers), "one token map"
        assert rows0.hasher.tail_len <= 3, rows0.hasher.tail_len
        m = len(items)
        arr = np.zeros((m, ITEM_W), dtype=np.int64)
        carry, keep = None, []
        for j, (key, off, rows, valid, mode, st, start, prev, note, eng) in enumerate(items):
            h = 0
            if mode == "history" or note:
                ht = st.ensure_history()
                h = ht.data_ptr()
                keep.append(ht)
            pv = [] if prev is None else [int(x) & 0xFFFFFFFF for x in list(prev)[-3:]]
            arr[j] = (key, off, rows, valid, MODE[mode], h, start, len(pv), *(pv + [0] * (3 - len(pv))), note, eng)
            if mode == "carried" and start > 0:
                if carry is None:
                    carry = np.zeros((len(layers), m), dtype=np.uint64)
                for li, i in enumerate(layers):
                    t = st.tail[i].long().contiguous()
                    keep.append(t)
                    carry[li, j] = t.data_ptr()
        job = host = p = None
        if items and first in self._engram_full and rows0._packed is not None:
            p = rows0.upload_pieces(n, single=single)
            host, tiles = rows0.chain_stage(n, p)
            job = (tiles, n, rows0.packed)
        self._ids_pending = pending
        tails = pending.start_setup(
            src_geo, arr, carry, len(layers), rows0.hasher, first, job, self._hide_threads, keep=keep
        )
        k = int(tails.shape[-1])
        old, new = tails[0].reshape(-1, k).unbind(0), tails[1].reshape(-1, k).unbind(0)
        by = {}
        for li, i in enumerate(layers):
            for j, it in enumerate(items):
                o, w = old[li * m + j], new[li * m + j]
                by[(i, it[0])] = (o, w)
                if it[5] is not None:
                    it[5].tail[i] = w
        return {"pending": pending, "ids": pending.nat, "tails": by, "first": first, "host": host, "pieces": p}

    def _first_job(self, plan: dict, i: int, dev, job: tuple) -> tuple:
        """HS.3: the first engram layer's worker job: wait for the chain and upload what it staged (_chain_job), or the
        chain first and then the job as before (_after_chain: no resident table / no TP-sharded rows)."""
        pending = plan["pending"]
        if plan["host"] is not None and i == plan["first"]:
            assert (len(dev) if isinstance(dev, list) else 1) == plan["pieces"], ("upload pieces moved", plan["pieces"])
            return (self._chain_job, pending, plan["host"], dev)
        return (self._after_chain, pending, *job)

    def _begin_engram_chain(self, plan: dict, start: int) -> None:
        """HS.3 (IDS_READ_ASYNC=on), a single chunk: _begin_engram_async with the chain running (_chain_plan): this
        thread allocates every layer's device rows (the same order); the first engram layer's worker job waits for the
        chain and uploads its staged rows; the later layers' jobs (fill_tp on the chain's ids and tails, as before) run
        after it on the one worker thread (FIFO)."""
        n = plan["pending"].numel()
        ids = plan["ids"]
        first = None
        for i, rows in self.engram.items():
            tail, new_tail = plan["tails"][(i, 0)]
            _free(self._engram_dev.pop(i, None))
            th = self._hide_threads
            if i in self._engram_full:
                dev = rows.allocate_tp(n, rows.upload_pieces(n, single=True))
                job = (rows.fill_tp, dev, ids, tail, None, new_tail, th)
            else:
                dev = rows.allocate(n)
                job = (rows.fill, dev, ids, tail, None, new_tail, th, True)
            self._engram_dev[i] = dev
            if first is None:
                first = i
                self._engram_jobs[i] = self._engram_pool.submit(*self._first_job(plan, i, dev, job))
            else:
                self._engram_pending[i] = job
        self._hide_trigger = None if first is None else first + self._hide_defer

    @staticmethod
    def _chain_job(pending, host, dev) -> dict:
        """HS.3, engram worker: the first engram layer's job: wait for the chain (one GIL release), then the upload."""
        times = dict(pending.wait())
        times["upload"] = TtEngramRows.upload(host, dev)
        return times

    @staticmethod
    def _after_chain(pending, fn, *args) -> dict:
        """HS.3, engram worker: a first job the chain does not stage (no resident table / no TP-sharded rows): the
        chain first, then the job as before."""
        times = dict(pending.wait())
        times.update(fn(*args))
        return times

    # ------------------------------------------------------------------ PACKED=on (PB.3, tt/packed_device.py)
    def begin_packed(self, desc, tokens: torch.Tensor, states: list, last: bool | None = None, inp=None) -> None:
        """PB.3 (PACKED=on): begin a packed chunk. ``desc``: tt/packed.ChunkDescriptor (lanes of desc.lane_rows rows);
        ``tokens``: the chunk's natural-order ids [chunk] (each lane its segment's ids, PAD_ID elsewhere: past a
        segment's end and in empty lanes); ``states``: per lane the segment's slot state (None for an empty lane).
        Host work per segment as the adapter's single-request chunk does it (the slot's id history and engram tails:
        note_tokens; begin_chunk's per-chunk fields, kept per segment), then the engram rows of all lanes in one job a
        layer (_begin_engram_packed). ``model.layer`` then runs the packed layer (layer_packed) until end_packed (or the
        next begin_chunk / begin_packed)."""
        from . import host_clamp, worker_repin
        from .attention import prefill_end
        from .ids_read import PendingIds
        from .packed_device import FIELDS, PackedChunk, SegRun

        host_clamp.ensure()  # UC.1 (HOST_UCLAMP, call-time): a compare unless the value changed
        worker_repin.ensure()  # WR.1 (HOST_WORKER_REPIN, call-time): a compare unless the value changed
        assert self.tail_of is None and not self.replay, "PACKED=on: no decoder tail"
        assert int(desc.chunk) == self.chunk, (desc.chunk, self.chunk)
        self.end_packed()
        self.wait_engram()  # (a job of the last chunk whose layer did not run)
        glued = getattr(desc, "glued", False)  # PB.7 (PACKED_GLUED=on): segments back to back (tt/packed.GluedChunk)
        # HS.3 (IDS_READ_ASYNC=on): ``tokens`` a PendingIds: the id history, the tails and the first engram layer's
        # rows made by the C++ chain (a glued chunk with engram layers; anything else takes the ids here)
        pending = tokens if isinstance(tokens, PendingIds) and glued and self.engram else None
        if isinstance(tokens, PendingIds) and pending is None:
            tokens = tokens.get()
        ids = pending.nat if pending is not None else tokens.reshape(-1).long()
        assert ids.numel() == self.chunk, (ids.numel(), self.chunk)
        if glued:
            assert desc.prefill_end == settings.get("PREFILL_END"), (desc.prefill_end, settings.get("PREFILL_END"))
            assert desc.tile_aligned(), "PACKED_GLUED: every segment's model rows whole tiles (block-aligned starts)"
        plan = None
        if (
            pending is not None and not pending.src_ready
        ):  # HS.4 (HOST_SETUP_CPP=on): tails, notes, map and chain in C++
            items = []
            for lane, s in desc.live():
                st = states[lane]
                assert st is not None, f"lane {lane}: no slot state"
                run_end = prefill_end(s.end)
                if run_end <= s.start:
                    continue
                v = run_end - s.start
                items.append((lane, desc.lane_off(lane), v, v, "history", st, int(s.start), None, 1, desc.in_off(lane)))
            plan = self._setup_plan(pending, items, single=False, src_geo=(1, 0, 0))
        elif pending is not None:  # HS.3: the chain starts before the segments' setup (its plan is host only)
            items, hist = [], []
            for lane, s in desc.live():
                st = states[lane]
                assert st is not None, f"lane {lane}: no slot state"
                run_end = prefill_end(s.end)
                if run_end <= s.start:
                    continue
                off = desc.lane_off(lane)
                st.note_tail(s.start)  # (the tails now: the history before s.start; the id history in the chain)
                hist.append((st, off, run_end - s.start, s.start))
                items.append((lane, off, run_end - s.start, st, s.start))
            plan = self._chain_plan(pending, items, hist, single=False)
        lr = None if glued else desc.lane_rows
        segs, idle = [], []
        for lane, s in desc.live():
            st = states[lane]
            assert st is not None, f"lane {lane}: no slot state"
            run_end = prefill_end(s.end)
            if run_end <= s.start:  # (PREFILL_END=cap: nothing below cap: its snapshot at cap and its acks only)
                # DS41-446 (PK8.1): its engram tails as of run_end (a fresh 1-token request in a reused slot would keep
                # the previous occupant's tails; note_tokens of no ids: history untouched, tails from history < run_end)
                st.note_tail(run_end)  # (= note_tokens of no ids: the history untouched)
                idle.append(SegRun(lane, s, st, run_end))
                continue
            off = desc.lane_off(lane) if glued else lane * lr
            if plan is None:  # (HS.3: the chain's plan noted the tails and the history)
                st.note_tokens(ids[off : off + (run_end - s.start if glued else lr)], s.start, run_end)
            self.state = st
            self.begin_chunk(None, s.start, last=last, write_start=s.gws, engram=False)
            segs.append(SegRun(lane, s, st, run_end, {f: getattr(self, f) for f in FIELDS}))
        assert segs or idle, "an empty packed chunk"
        self._packed_inp = inp  # (PB.7C: the engine input, whose tail carries a glued chunk's header)
        try:
            pk = PackedChunk(self, desc, segs, idle)
        finally:
            self._packed_inp = None
        pk.bind()
        self._packed = pk
        if segs:
            pk.enter(segs[0])
        if plan is not None:
            if segs:  # (no segment computes: the chain only waits for the read, as the off path begins no rows)
                self._begin_engram_glued(ids, desc, segs, plan)
        elif self.engram and segs:
            if glued:
                self._begin_engram_glued(ids, desc, segs)
            else:
                self._begin_engram_packed(ids, desc, segs)

    def end_packed(self) -> None:
        """PB.3: the packed chunk is over (the slot caches' buffer keys back to today's)."""
        pk, self._packed = self._packed, None
        if pk is not None:
            pk.unbind()

    def _begin_engram_packed(self, ids: torch.Tensor, desc, segs: list) -> None:
        """PB.3: every engram layer's rows of the packed chunk in one host job (as _begin_engram_async with HOST_HIDE):
        each lane hashed with its own slot's tail over its own valid rows (an empty lane: zero rows), written into its
        chips' shares of the TP-sharded upload (TtEngramRows.fill_tp_lanes)."""
        assert self._engram_pool is not None and self._host_hide, "PACKED=on: ENGRAM_ASYNC=on with HOST_HIDE=on"
        assert all(i in self._engram_full for i in self.engram), "PACKED=on: the TP-sharded engram rows (HOST_HIDE)"
        by_lane = {r.lane: r for r in segs}
        chips = desc.lane_chips(self.sp, self.tp)
        lr = desc.lane_rows
        first = None
        for i, rows in self.engram.items():
            lanes = []
            for lane in range(desc.lanes):
                lid = ids[lane * lr : (lane + 1) * lr].contiguous()
                c0, nc = chips[lane][0], len(chips[lane])
                r = by_lane.get(lane)
                if r is None:  # (an empty lane, or one that computes nothing: zero rows)
                    lanes.append((c0, nc, lid, rows.new_tail().long().contiguous(), 0, None))
                    continue
                tail = rows.new_tail() if r.start == 0 else r.state.tail[i]
                tail = tail.long().clone().contiguous()
                v = r.run_end - r.start
                new_tail = rows.next_tail(lid, tail, v)
                r.state.tail[i] = new_tail
                lanes.append((c0, nc, lid, tail, v, new_tail.long().contiguous()))
            _free(self._engram_dev.pop(i, None))
            dev = rows.allocate_tp(ids.numel(), rows.upload_pieces(ids.numel()))  # (PB.3K: pieces, non-blocking)
            self._engram_dev[i] = dev
            job = (rows.fill_tp_lanes, dev, lanes, self._hide_threads)
            if first is None:
                first = i
                self._engram_jobs[i] = self._engram_pool.submit(*job)
            else:
                self._engram_pending[i] = job
        self._hide_trigger = None if first is None else first + self._hide_defer

    def _begin_engram_glued(self, ids: torch.Tensor, desc, segs: list, plan: dict | None = None) -> None:
        """PB.7 (PACKED_GLUED=on): _begin_engram_packed for a glued chunk: every engram layer's rows in one host job
        (TtEngramRows.fill_tp_glued: each segment hashed with its own slot's tail over its own model rows, which may
        start inside a chip's share; the tail pad zero).
        HS.3 (``plan``: _chain_plan's, the chain running; ``ids`` its ``nat``): every segment's ids are views of it and
        its tails the plan's (the tail before, the one the chain writes); the first engram layer's worker job waits for
        the chain and uploads its staged rows (_first_job), the later layers' jobs (fill_tp_glued, as before) run after
        it on the one worker thread (FIFO)."""
        assert self._engram_pool is not None and self._host_hide, "PACKED=on: ENGRAM_ASYNC=on with HOST_HIDE=on"
        assert all(i in self._engram_full for i in self.engram), "PACKED=on: the TP-sharded engram rows (HOST_HIDE)"
        by_lane = {r.lane: r for r in segs}
        first = None
        for i, rows in self.engram.items():
            jobs = []
            for k in range(desc.lanes):
                r = by_lane.get(k)
                off, v = desc.lane_off(k), (0 if r is None else r.run_end - r.start)
                if r is not None:
                    lid = ids[off : off + v]  # (a contiguous view of a 1-D tensor)
                    if plan is not None:  # (HS.3: the tail before and the one the chain writes, the slot's already)
                        tail, new_tail = plan["tails"][(i, k)]
                    else:
                        tail = rows.new_tail() if r.start == 0 else r.state.tail[i]
                        tail = tail.long().clone().contiguous()
                        lid = lid.contiguous()
                        new_tail = rows.next_tail(lid, tail, v)
                        r.state.tail[i] = new_tail
                    jobs.append((off, lid, tail, new_tail.long().contiguous()))
                pad = (desc.ext(k) - v) if getattr(desc, "align", 0) else 0
                if pad:  # (PB.9G: a segment's last chip past its rows, an idle segment's chip: zero rows, as the tail)
                    jobs.append(
                        (off + v, torch.zeros(pad, dtype=torch.int64), rows.new_tail().long().contiguous(), None, 0)
                    )
            _free(self._engram_dev.pop(i, None))
            dev = rows.allocate_tp(ids.numel(), rows.upload_pieces(ids.numel()))
            self._engram_dev[i] = dev
            job = (rows.fill_tp_glued, dev, jobs, self.chunk, self._hide_threads)
            if first is None:
                first = i
                if plan is not None:
                    job = self._first_job(plan, i, dev, job)
                self._engram_jobs[i] = self._engram_pool.submit(*job)
            else:
                self._engram_pending[i] = job
        self._hide_trigger = None if first is None else first + self._hide_defer

    def layer_packed(self, i: int, h):
        """PB.3: layer i of the packed chunk (begin_packed): the token-wise steps once over every row, the attention
        steps per segment (TtDS41Block.packed), then each segment's served window snapshot; DECODER_SKIP=decode's
        decoder as on a single-request chunk, per segment (layer 20: kv_only of every segment, 21-39 skipped)."""
        pk = self._packed
        segs = pk.segs
        if i in self._decoder_set:
            assert self.skip_mode == "decode", f"PACKED=on: DECODER_SKIP={self.skip_mode} is not packed"
            for r in segs:
                r.state.window[i].skip(r.start, r.start + self.chunk)
            if i in self.kv_only and segs:
                return self.blocks[i].kv_only_packed(h, pk)
            assert isinstance(h, Skipped), f"layer {i}: DECODER_SKIP skips it on this chunk"
            return h
        out = self.blocks[i].packed(h, pk) if segs else h
        # PB.9G (chip-aligned lanes): every segment's snapshot of the layer in ONE program (SnapshotSend.multi; one
        # arrival counter a (segment, block)); SN.1 PACKED_SNAPSHOT_SEND=once: SnapshotSend.once (snapshot_send.
        # send_batch); a trivial chunk: its own send
        batch = None if pk.trivial else []
        for j, r in enumerate(segs):
            pk.enter(r)
            self._snapshot(i, r.start, r.state, r.run_end, send=j, batch=batch)
            pk.leave(r)
        for j, r in enumerate(pk.idle, len(segs)):  # (PREFILL_END=cap, cap <= start: the snapshot at cap, _acks_only)
            c = r.state.window[i]
            if c.snap is not None and not (self.skip_mode == "decode" and i in self.decoder):
                c.write_snapshot(r.run_end, send=j, batch=batch)
        if batch:  # SN.1: PACKED_SNAPSHOT_SEND=once one SNAP_ONCE call (owners' multicasts), per_segment multi
            from .snapshot_send import send_batch

            send_batch(batch)
        if segs:
            pk.enter(segs[0])
        return out

    def _submit_pending(self) -> None:
        """HOST_HIDE=on (P.78): every held engram job to the worker, layer order."""
        for i in sorted(self._engram_pending):
            fn, *args = self._engram_pending.pop(i)
            self._engram_jobs[i] = self._engram_pool.submit(fn, *args)
        self._hide_trigger = None

    def wait_engram(self) -> None:
        """ENGRAM_ASYNC=on: every engram job of this chunk done (its rows enqueued on CQ 0); HS.3: the chunk's C++ chain
        too (the slots' id history and tails are complete after it)."""
        self._submit_pending()
        for i in list(self._engram_jobs):
            self._wait_job(i)
        pending, self._ids_pending = self._ids_pending, None
        if pending is not None:
            self.engram_times["ids"] = pending.wait()

    def _wait_job(self, layer: int) -> None:
        if layer in self._engram_pending:  # HOST_HIDE=on: reached before its trigger layer (a shorter layer list)
            self._submit_pending()
        job = self._engram_jobs.pop(layer, None)
        if job is None:
            return
        t0 = time.perf_counter()
        times = job.result()
        times["wait"] = (time.perf_counter() - t0) * 1e3
        self.engram_times[layer] = times
        if "ids_wait" in times:  # (HS.3: the chain's times, with the layer job that waited for it)
            self.engram_times["ids"] = times

    def prefetch_history(self) -> None:
        """HISTORY_GATHER_HIDE=on (P.75; STATIC_TABLES=off, HISTORY_GATHER=rows): every gathered source's history
        [0, c S) of the active state (complete before the chunk) gathered into the source's own buffer
        (tt/history_gather.prefetch), enqueued at the chunk's first engram wait, where the device idles for the host's
        rows (P.73). Once a chunk; the sources' layers then gather only the chunk's own periods."""
        start, self._pf_start = self._pf_start, None
        st = self.state
        if start is None or st is None or self.tail_of is not None:
            return
        for i in sorted(self.history_sources()):
            c = st.compress.get(i)
            if c is not None and i not in st.shared_compress:
                history_gather.prefetch(c.ckv, start, self.chunk)

    def index_sources(self) -> set:
        """P.76: the KV sources whose index keys some indexer of this chunk scores: every loaded block with an
        indexer, but none skipped this chunk (DECODER_SKIP=decode: the decoder layers never run their indexer; exact
        / replay128: a not-last chunk skips the decoder)."""
        skipped = self._decoder_set if (self.skip_mode == "decode" or self._skip) else frozenset()
        return {b.kv_src for i, b in self.blocks.items() if b.indexer is not None and i not in skipped}

    def prefetch_index_keys(self, only: int | None = None, keep: bool = False) -> None:
        """INDEX_K_SOURCE=served (P.76): every scored source's served index rows [0, c wr) of the active state
        (complete before the chunk) decoded into the source's buffer (tt/index_keys.prefetch), enqueued at the
        chunk's first engram wait (the device idles for the host's rows, P.73 / P.75). Once a chunk; the indexer then
        decodes only the chunk's own W blocks."""
        start = self._kpf_start
        if not keep:  # (GZ.1 GATHER_ENGINE_KEYS_EARLY: one source a call, the start kept for the next ones)
            self._kpf_start = None
        st = self.state
        if start is None or st is None or self.tail_of is not None:
            return
        for i in sorted(self.index_sources()):
            if only is not None and i != only:
                continue
            c = st.compress.get(i)
            if c is not None and getattr(c.index_k, "k_served", False):
                index_keys.prefetch(c.index_k, start)

    def take_engram_rows(self, layer: int) -> ttnn.Tensor:
        pk = self._packed
        if pk is not None:  # PB.3: every segment's prefetch, each into its lane's buffers (once a chunk)
            if not pk.prefetched:
                pk.prefetched = True
                pk.prefetch()
        else:
            sg, self._sg_start = self._sg_start, None
            if sg is not None and self._pf_start is not None and single_gather.begin(self, sg):
                self._pf_start = None  # GS.1 (SINGLE_GATHER_AT=engram): the engine has the history sends from here
            if self._pf_start is not None:  # P.75: before the wait (the first engram layer of the chunk)
                self.prefetch_history()
            if self._kpf_start is not None:  # P.76: likewise the served index keys' history
                self.prefetch_index_keys()
        # GS.1: a single chunk's engine walks beside the wait (the device idles for the host's rows, P.73)
        single_gather.idle(lambda: self._wait_job(layer))  # ENGRAM_ASYNC=on: layer 1 waits for its own job only
        t = self._engram_dev.pop(layer, None)
        assert t is not None, f"layer {layer}: no engram rows for this chunk (begin_chunk(tokens, start) first)"
        if isinstance(t, list):  # PB.3K (PACKED_HOST_FAST=on): the share uploaded in row blocks (upload_pieces)
            parts = t
            t = ttnn.concat(parts, dim=2, memory_config=DRAM, sub_core_grids=sub_cores())
            for x in parts:
                dealloc(x)
        full = self._engram_full.get(layer)
        if full is None or t.shape[-2] == full.shape[-2]:
            return t
        # HOST_HIDE=on (P.78): each chip's 1 / TP share gathered over TP (rows, dim 2) into the layer's load-time buffer
        if ccl._fits(t, 2):
            ccl.all_gather(t, 2, TP_AXIS, out=full)  # (high_bw_all_gather into ``full``: hand back that very object)
            dealloc(t)
            return full
        out = ccl.all_gather(t, 2, TP_AXIS)  # (no fabric gather here: a fresh tensor, freed by the block)
        dealloc(t)
        return out

    def embed(self, tokens: torch.Tensor, start: int = 0, dev_ids=None) -> DevH:
        """Natural-order ids of one chunk (PAD_ID past actual_end clamped into the vocabulary, K-72: those rows are pad
        and never reach a cache) -> layer 0's input: the embedding on all 4 streams, the pending pre one-hot.
        ``dev_ids`` (POS_DYNAMIC=on, MB.2): those ids already on the device ([1, W] uint32 a chip, ``reorder_ids``;
        consumed): no upload."""
        if isinstance(dev_ids, ServerIds):  # NC.9 (NATIVE_FUSIONS=on): the reorder is the embedding's reader
            e = self._ids_reorder.embed(
                dev_ids.inp,
                dev_ids.start,
                dev_ids.valid,
                self.embed_w,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat16,
                memory_config=DRAM,
                max_grid=dm_grid(),
            )
            return self._embed_rest(e)
        if dev_ids is None:
            from .ids_read import resolve

            dev_ids = self._host_emb_ids(resolve(tokens))  # (HS.3: a PendingIds waits for its chain here)
        e = ttnn.bringup.ds41.embedding(
            dev_ids, self.embed_w, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=DRAM, max_grid=dm_grid()
        )
        dealloc(dev_ids)
        return self._embed_rest(e)

    def reorder_ids(self, inp, start: int, valid: int):
        """POS_DYNAMIC=on (MB.2): the engine's device input (uint32 [SP, 1, W], the server's order) -> each chip's
        natural-order embedding ids [1, W] on the device (tt/page_copy.IdsReorder; positions >= ``valid`` and ids past
        the vocabulary -> vocab - 1, as ``_host_emb_ids``). A new tensor (``embed(dev_ids=)`` consumes it).
        NATIVE_FUSIONS=on (NC.9; the only path since CU.2 removed the stand-alone reorder): a ``ServerIds`` (the
        engine's input, start, valid; nothing on the device yet), which ``embed`` turns into the natural-order rows
        with the reorder as the embedding's reader (same bytes)."""
        if getattr(self, "_ids_reorder", None) is None:
            from .page_copy import IdsReorder

            self._ids_reorder = IdsReorder(self.mesh, self.chunk, self.vocab)
        return ServerIds(inp, int(start), int(valid))

    def _host_emb_ids(self, tokens: torch.Tensor):
        ids = tokens.reshape(-1).long().clamp(0, self.vocab - 1).to(torch.int32)
        assert ids.numel() == self.chunk, (ids.numel(), self.chunk)
        return from_torch(
            ids.reshape(self.sp, self.chunk // self.sp).contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
        )

    def _embed_rest(self, e) -> DevH:
        rows, w = self.chunk // self.sp, self.cfg.dim // self.tp
        e4 = ttnn.reshape(e, [1, 1, rows, w], sub_core_grids=sub_cores(e))
        if self._splice_now:
            spliced = self._image_splice.apply(e4)
            dealloc(e4)
            if e.is_allocated():
                dealloc(e)
            e = e4 = spliced
        # OWN_ROWS (P.23): the chip's own rows, whole hidden (one all_to_all over TP a chunk)
        er = cols_to_rows(self.mesh, e4)
        if er is not e4:
            dealloc(e4)  # (a view of e's buffer, K-1: e goes with it)
            if e.is_allocated():
                dealloc(e)
            e = e4 = er
        # BF16_ACTIVATIONS (P.20): the bf16 embedding rows as they are
        streams = ttnn.concat([e4] * HC, dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
        dealloc(e4)
        if e.is_allocated():
            dealloc(e)
        return DevH(streams, ttnn.clone(self.pre0, memory_config=DRAM))

    def layer(self, i: int, h: DevH, start: int, state: DS41DeviceState, end: int | None = None) -> DevH:
        if self._packed is not None:  # PB.3 (PACKED=on): begin_packed's segments (start / state / end unused)
            out = self.layer_packed(i, h)
            if self._hide_trigger is not None and i >= self._hide_trigger:
                self._submit_pending()
            return out
        out = self._layer(i, h, start, state, end)
        if self._hide_trigger is not None and i >= self._hide_trigger:  # HOST_HIDE=on (P.78): the held engram jobs
            self._submit_pending()
        return out

    def _layer(self, i: int, h: DevH, start: int, state: DS41DeviceState, end: int | None = None) -> DevH:
        if self._sg_start is not None and single_gather.at() == "layer0":  # GS.1 (SINGLE_GATHER_ENGINE=on): the
            # history sends on the gather engine from the chunk's first executed layer
            sg, self._sg_start = self._sg_start, None
            if self._pf_start is not None and single_gather.begin(self, sg):
                self._pf_start = None  # (the engine has them: no serial prefetch at the engram wait)
        if i in self._decoder_set:  # DECODER_SKIP=exact (P.30) / replay128 (P.31)
            if self._skip:  # not the request's last chunk: layer 20's KV projection only, the rest skipped
                state.window[i].skip(start, start + self.chunk)
                if i in self.kv_only:
                    return self.blocks[i].kv_only(h, start, state, end)
                assert isinstance(h, Skipped), f"layer {i}: DECODER_SKIP skips it on this chunk"
                return h
            self.require_full(i)  # DL.1: a prefill load runs the decoder only skipped
            if i == self.decoder[0]:
                self._check_last_start(start, start + self.chunk if end is None else int(end), state)
            if self._tail_mode:  # replay128, the request's last chunk: the decoder on its tail only
                out = self._tail_layer(i, h, start, state, end)
                if self.tail_from_cap():  # (P.43: the tail holds [cap - 128, cap): every layer's snapshot)
                    self._snapshot(i, start, state, end, src=self.tail_state(state).window[i])
                return out
            out = self.blocks[i](h, start, state, end)
            state.window[i].computed(start, start + self.chunk)
            self._snapshot(i, start, state, end)
            return out
        out = self.blocks[i](h, start, state, end)
        self._snapshot(i, start, state, end)
        return out

    def _snapshot(
        self, i: int, start: int, state: DS41DeviceState, end: int | None, src=None, send: int = 0, batch=None
    ) -> None:
        """WINDOW_KV_KEEP=snapshot128 (P.42): layer i's served window snapshot after its window write of the chunk
        [start, end) (device ops; before the layer's ack), unless the caller marked the chunk not the request's last.
        ``src`` (P.43, replay128's tail): the window cache whose ring holds the rows (the tail state's)."""
        c = state.window[i]
        if c.snap is not None and self._snap:
            c.write_snapshot(start + self.chunk if end is None else int(end), src=src, send=send, batch=batch)

    def _tail_layer(self, i: int, h, start: int, state: DS41DeviceState, end: int | None) -> TailH:
        """DECODER_SKIP=replay128 (P.31), the request's last chunk [start, end). The first decoder layer (20): its KV
        projection over the whole chunk (kv_only: the compressed KV and index keys every decoder layer reads), then
        the tail [dec_start, end), dec_start = the 32-aligned start of the last <= 128 rows, moved to the tail model's
        layout (``_to_tail``) and run through its block; every later decoder layer runs the tail model's block. Every
        tail layer's window is truncated at dec_start (no carry: start class 0, the rows before it are not read).
        Returns the tail's boundary (TailH); ``final_norm`` takes it."""
        tail, ts = self.tail, self.tail_state(state)
        if i == self.decoder[0]:
            end = start + self.chunk if end is None else int(end)
            assert isinstance(h, DevH) and not isinstance(h, TailH), f"layer {i}: the tail starts here"
            for j in self.kv_only:  # (the decoder's KV sources: layer 20)
                assert j == i, (j, i)
                self.blocks[i].kv_only(h, start, state, end)
            dec = self.tail_start(start, end)  # (SKIP_TAIL_START, P.43)
            self._tail_at = (dec, end)
            if ts.memo is not None:
                ts.memo.clear()
            for c in ts.window.values():
                c.truncate(dec)
            x = self._to_tail(h, dec - start, end - dec)
            tail.mask_images([(max(a, dec), b) for a, b in self.image_spans if b > dec], dec)
            out = tail.blocks[i](x, dec, ts, end)
        else:
            assert (
                isinstance(h, TailH) and self._tail_at is not None
            ), f"layer {i}: the tail runs from {self.decoder[0]}"
            dec, end = self._tail_at
            out = tail.blocks[i](h, dec, ts, end)
        return TailH(out.streams, out.pre, out.stats)

    def final_norm(self, h: DevH) -> ttnn.Tensor:
        """rms(sum_n pre_n stream_n) w -> [1, 1, S/SP, H/TP] (hidden split; bf16 under BF16_ACTIVATIONS=on; OWN_ROWS:
        [1, 1, S/(SP TP), H], the chip's own rows). DECODER_SKIP=exact (P.30): a skipped chunk's Skipped marker is
        handed on (no final norm: no layer computed the chunk's last rows)."""
        if isinstance(h, Skipped):
            return h
        if isinstance(h, TailH):  # DECODER_SKIP=replay128 (P.31): the tail's rows, in the tail's layout
            return TailHidden(self.tail.final_norm(DevH(h.streams, h.pre)), *self._tail_at)
        x = self.final_collapse(h.streams, h.pre)
        out = self.final_norm_mod(x)
        dealloc(x)
        return out

    # ------------------------------------------------------------------ harness boundary (host)
    def from_host(self, h: torch.Tensor, start: int = 0) -> DevH:
        """Packed block input rows [S, 4H + 4] (natural order) -> DevH."""
        hidden = self.cfg.dim
        assert h.shape[-1] == HC * hidden + HC, h.shape
        pre = h[:, HC * hidden :].float()
        if self.pre_w > HC:  # MHC_FUSED=on: the boundary's pre is [S, 24] wide (columns 4.. unread)
            pre = torch.nn.functional.pad(pre, (0, self.pre_w - HC))
        # OWN_ROWS (P.23): the chip's own rows, every column
        return DevH(
            own_rows_to_device(self.mesh, h[:, : HC * hidden], stream_dtype()), own_rows_to_device(self.mesh, pre)
        )

    def to_host(self, h) -> torch.Tensor:
        """DevH -> the reference's packed [S, 4H + 4]; a hidden-split tensor (the final norm) -> [S, H]. DECODER_SKIP=
        replay128 (P.31): a TailH / TailHidden -> the tail chunk's rows [tail_chunk, ..] (positions from its ``start``;
        real up to ``end``)."""
        if isinstance(h, TailHidden):
            return self.tail.to_host(h.t)
        if isinstance(h, TailH):
            return self.tail.to_host(DevH(h.streams, h.pre))
        # OWN_ROWS (P.23): every tensor is the chips' own rows, concatenated in chip order
        if isinstance(h, DevH):
            s = own_rows_to_host(self.mesh, h.streams).float()
            return torch.cat([s, own_rows_to_host(self.mesh, h.pre, HC).float()], dim=-1)
        return own_rows_to_host(self.mesh, h).float()

    def logits(self, hidden, rows) -> torch.Tensor:
        assert self.head_w is not None, "built without the LM head"
        return torch.nn.functional.linear(self.to_host(hidden)[rows], self.head_w)

    def steady_state(self, start: int | None) -> None:
        """Framework F236 (FIX.16, owner 2026-10-31), called before each TIMED run of the profile: the next run at
        ``start`` takes the path of a chunk that follows a whole previous chunk (every layer's window carry from the
        kept tail, no carry rebuild from the served cache: TtWindowCache.steady). Values may differ from a real
        previous chunk (timing only). None, before an accuracy run: the normal path. Host only, no device work."""
        st = self.state
        if st is None:
            return
        if start is not None and settings.get("STEADY_STATE") == "off":  # (comparison: the rebuild in every run)
            start = None
        for c in st.window.values():
            c.steady(start)

    def free(self, h) -> None:
        _free(h)

    def sync(self) -> None:
        ttnn.synchronize_device(self.mesh)
