# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dnij port (DS41F-0183): dnijemcevic's DeepSeek-V4.1-Flash prefill (``deepseek_v41_flash_d_p``, its ``DS41PrefillRuntime``)
writing OUR decode ring's KV contract -- the "cheapest wiring" of STUDY.md 5(a) (tt-metal-ssport
models/demos/deepseek_v3_d_p/tt/v41/dnij/STUDY.md).

Their model keeps its own 5-config served caches (``tt/runners/kv_contract.py``) as PRIVATE state: its history gathers read
them every chunk. What the runner publishes (stages, KV chunk table) is OUR ``V41KvExport`` (``tt/v41/kv_export.py``): the
3-config ring contract (0_swa_window / 1_csa_unified / 2_index_k, CP2 chip-major). Per chunk:

1. The slot word of the chunk header (tt-d-gen ``mark_last_chunk`` + ``pd_decoder_cone``): bits 29 (marked) / 30 (the burst's
   last chunk) / 28 (a decoder chunk) are split off (``split_slot_word``). Under ``DS41_DECODER_SKIP=exact`` bit 28 is their
   ``last``: True runs all 40 layers (the decoder carry masked at the chunk's start), False the encoder + layer 20's KV head
   (``kv_only``); an unmarked header passes None (every layer: slow, never inexact -- as our runtime). ``off`` passes None
   (every layer, every chunk). ``decode`` (their default perf mode) forces False itself: the export then has no decoder
   windows and the ring must replay R >= 2541 (STUDY 5(b): a hand-off smoke test only).
2. An EMPTY chunk (actual_end == actual_start, tt-d-gen ``decline_cuts_prefill``) computes nothing: its ids tensor is freed
   and every contract layer is acknowledged (their adapter asserts start < end).
3. Chunk 0 of a request zeroes the slot's export rows (``zero_slot``). Their ``prefill_chunk`` then runs the chunk with no
   sink and no D2H service, so it acknowledges nothing and never synchronizes per layer.
4. Entries / index keys (the KV sources 2 / 8 / 14 at ratio 2, 20 at ratio 1): every source's ``TtServedRows.write`` of
   the slot's state is wrapped (``_install_taps``). Their ``TtCompressor.write`` (compressor.py:1283-1330) hands it the
   chunk's rows ``[1, 1, chunk / r, width]`` bf16 ROW_MAJOR, natural order, replicated, rows of incomplete groups zero
   (``TtServedRows.write``, compressor.py:757-763): the bf16 compressed KV and the bf16 RoPE'd index key, BEFORE their fp8
   192-byte encoding. The tap tilizes them and writes OUR rows through ``kv_export._write_entry_rows`` (bf16 entries, bfp8 of
   the bf16 key: our recipe's bytes). Layer 20 under ``exact`` runs ``kv_only`` on a skipped chunk, which writes too.
   After the chunk every source must have written exactly one (entries, keys) pair, or the chunk raises: an export short of
   a source would make the acks lie.
5. Windows: their per-layer 128-row served snapshot (``TtWindowCache.snap``, WINDOW_KV_KEEP=snapshot128: position p at row
   p % 128 for p in [cap - 128, cap)) is natural order when cap = actual_end is a multiple of 128 (KV_BLOCK_SIZE 128; the
   migrated prefix S' is), i.e. exactly our 128-row carry. Read back on the device (``CacheSlab.slice_rows``), tilized, and
   written as ``export_chunk`` writes a carry: layers 0 / 1 bfp8 into ``swa``, 2..39 ``_write_window`` (CP2 halves). The
   model writes the snapshots only on chunks not passed last=False; DNIJ_EXPORT_WINDOWS=every (default) also rewrites the
   snapshot of every layer whose window ring the chunk wrote (0..19 on an encoder chunk: ``write_snapshot`` from the ring, as
   their ``_acks_only`` does), so the export is complete at every chunk boundary, as our runtime's; ``snap`` exports only
   what the model wrote itself. Layers the chunk skipped (20..39 on an encoder chunk) keep their rows (zero after chunk 0).
6. ONE ``ttnn.synchronize_device``, then the reuse table (0 tokens by default) and one ack per
   contract layer (40), through the runner's sink: OUR runner's ``on_layer_complete(layer, request_id)`` callable, or THEIR
   runner's ``LayerCompletionSink.layers_completed(l, l + 1, slot, start, end)`` object (``AckSink``). THEIR runner routes
   those into its scheduler ring, which OUR tt-d-gen does not read: under ``DNIJ_ACK_BRIDGE=1`` the shim starts
   ``ack_bridge`` when their runner hands it that sink (the ring exists, the table / 'entering request loop' come later) and
   stops it at interpreter exit (after the runner's finally stopped the router); every chunk re-raises a bridge failure.
7. A burst's last chunk (bit 30) under ``exact``: the decoder must have started at 0 or >= CONE (2541) positions before the
   end for the decoder windows to be exact there (``decoder_cone.cone_exact``); logged, not fatal (as our runtime).

``compile`` runs their warm-up (their chunk kinds, no export), then OUR chunk kinds through this path (an encoder chunk, a
full and a partial decoder chunk: both window ring offsets) with the export, then zeroes the export.

Required settings (checked at construction, ``check_settings``): DS41_DECODER_SKIP exact | off | decode, DS41_SKIP_TAIL_START
=end under exact (their last-start check assumes a 2668-row pull-back; our cone is 2541 and tt-d-gen's last decoder chunk
may be shorter than 2688), DS41_KV_BLOCK_SIZE=128, DS41_WINDOW_KV_KEEP=snapshot128, DS41_CKV_FORMAT=bf16, DS41_PACKED=off.
"""

from __future__ import annotations

import atexit
import os
import time
from dataclasses import dataclass, field

from loguru import logger

import ttnn
from models.demos.common.prefill.prefix_reuse import decoder_chunk_flag, split_slot_word
from models.demos.deepseek_v3_d_p.tt.v41.decoder_cone import CONE, cone_exact
from models.demos.deepseek_v3_d_p.tt.v41.kv_export import (
    HEAD_DIM,
    INDEX_HEAD_DIM,
    RING,
    _write_entry_halves,
    _write_entry_rows,
    _write_window,
    build_v41_kv_chunk_table,
)

from . import ack_bridge
from .host_prefix import HostPrefix
from .rm_writer import RmWriter

# ---- DS41F-0178 (12-15) "ackco": fewer per-chunk host round trips on runs of restored chunks ------------------------------
# A restored chunk is host-bound (~5.0 ms from one to the next for ~1-1.7 ms of device page copies; MEASURED 12-15 on the
# serving runner). Two opt-in parts:
#   DNIJ_RING_IDS=1: the chunk's ids from tt-d-gen's host-ids ring (/dev/shm/tt_prefill_ids_<PREFILL_H2D_SERVICE_ID>, written
#     by the engine just before each H2D push under TT_DGEN_PREFILL_HOST_IDS=1; layout: common/prefill/runners/host_ids.py)
#     instead of a device read + mesh sync (adapter._host_ids). The ring holds the payload exactly as pushed, i.e. the
#     server-order rows the device read returns; a chunk not found in the ring (no file, overwritten, a foreign session)
#     falls back to the device read. DNIJ_RING_IDS_CHECK=1 (tests) also reads the device every chunk and raises on any
#     difference.
#   DNIJ_ACK_COALESCE=N (N >= 2, needs DNIJ_RING_IDS=1): a restored chunk's sync, reuse publish and 40 layer acks are held
#     while the ring already shows the NEXT pushed chunk (the engine pushes without waiting for acks, so the runner's next
#     read cannot depend on the held acks), for at most N chunks in a row. Then ONE mesh sync and every owed chunk's acks
#     in arrival order (the ack counter carries no identity: the n-th ack is the n-th (chunk, layer) pushed). Any computed
#     or empty chunk settles what is owed BEFORE its own work, so restored KV never waits behind a compute. An ack still
#     goes out only after a mesh sync that covers its chunk's device work (tt-d-gen ships that layer's KV on it).
ENV_RING_IDS = "DNIJ_RING_IDS"
ENV_RING_IDS_CHECK = "DNIJ_RING_IDS_CHECK"
ENV_ACK_COALESCE = "DNIJ_ACK_COALESCE"


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


SNAP = 128  # their snapshot rows a layer (tt/attention.SNAP = the window) == the export's carry block
ALIGN = 128  # a hand-over chunk boundary (kv_export._carry_ring_block)
SKIP_MODES = ("exact", "off", "decode")
WINDOW_MODES = ("every", "snap")


def windows_mode() -> str:
    m = os.environ.get("DNIJ_EXPORT_WINDOWS", "every")
    if m not in WINDOW_MODES:
        raise ValueError(f"DNIJ_EXPORT_WINDOWS={m!r}: expected one of {WINDOW_MODES}")
    return m


EXPORT_MODES = ("on", "off")


def export_mode() -> str:
    """DNIJ_EXPORT=off (BENCHMARK ONLY, 12-03): the taps and the window export return at once and zero_slot is skipped, so a
    chunk's wall is their model + the sync + the acks without OUR V41KvExport -- the same-host baseline for the export's cost.
    The ring would read stale / zero KV: never serve with it."""
    m = os.environ.get("DNIJ_EXPORT", "on")
    if m not in EXPORT_MODES:
        raise ValueError(f"DNIJ_EXPORT={m!r}: expected one of {EXPORT_MODES}")
    return m


# ---- host-only rules (the T0 tests check these) ----------------------------------------------------------------------------
def chunk_flags(word: int, skip_mode: str) -> tuple:
    """(slot, burst_last, last) of a chunk header's slot word: ``burst_last`` bit 30 (None on an unmarked header), ``last``
    the value their ``prefill_chunk(last=...)`` takes -- under exact bit 28 (True: run the decoder; None on an unmarked
    header: every layer), else None."""
    if skip_mode not in SKIP_MODES:
        raise ValueError(f"DECODER_SKIP={skip_mode!r} is not served by the dnij port (one of {SKIP_MODES})")
    slot, burst_last = split_slot_word(int(word))
    last = decoder_chunk_flag(int(word)) if skip_mode == "exact" else None
    return int(slot), burst_last, last


def model_chunk_mode(skip_mode: str, last) -> tuple:
    """(skip, snap) their model takes for a chunk passed ``last`` (begin_chunk, model.py:1553-1554; their adapter's _run
    passes False under decode): ``skip`` the decoder layers (20..39) do not run (layer 20: its KV head only), ``snap`` every
    layer's served window snapshot is rewritten."""
    if skip_mode == "decode":
        last = False
    skip = skip_mode != "off" and last is False
    snap = last is not False or skip_mode == "decode"
    return skip, snap


def window_layers(layer_ids, decoder_set, skip: bool, snap: bool, mode: str) -> list:
    """[(layer, rewrite)] whose window the export takes after a chunk: every layer whose window ring the chunk wrote (not the
    decoder on a skipped chunk); ``rewrite`` = the shim writes the snapshot first (the model did not: snap False), only in
    mode ``every``."""
    out = []
    for i in layer_ids:
        if skip and i in decoder_set:
            continue
        if snap:
            out.append((i, False))
        elif mode == "every":
            out.append((i, True))
    return out


def check_settings(get) -> list:
    """Problems with their model's settings (``get(name)``, tt/settings.settings.get) for the port; [] = fine."""
    bad = []
    skip = get("DECODER_SKIP")
    if skip not in SKIP_MODES:
        bad.append(f"DS41_DECODER_SKIP={skip}: the port serves {SKIP_MODES} (replay128's tail is approximate)")
    if skip == "exact" and get("SKIP_TAIL_START") != "end":
        bad.append(
            f"DS41_SKIP_TAIL_START={get('SKIP_TAIL_START')}: under exact the port needs end (their cap check wants a "
            "2668-row pull-back; tt-d-gen's cone is 2541 and its last decoder chunk may be shorter)"
        )
    for name, want in (("KV_BLOCK_SIZE", 128), ("WINDOW_KV_KEEP", "snapshot128"), ("CKV_FORMAT", "bf16")):
        if get(name) != want:
            bad.append(f"DS41_{name}={get(name)}: the port needs {want}")
    if get("PACKED") != "off":
        bad.append(f"DS41_PACKED={get('PACKED')}: the port exports single-request chunks only")
    return bad


class AckSink:
    """The runner's layer acks, either API: OUR runner (tt-metal-1017-serve prefill_runner.build_layer_completion_sink) hands
    a callable ``on_layer_complete(layer_idx, request_id)``; THEIR runner (this tree's prefill_runner + layer_completion_ring_
    writer) a ``LayerCompletionSink`` with ``layers_completed(layer_start, layer_end, slot, pos_start, pos_end)``; our
    runtime's older ``set_layer_ack_channel`` a channel taking ``inject(1)`` per layer. One ack per layer, in layer order.
    """

    def __init__(self):
        self._fn = self._obj = self._chan = None
        self.records = (
            0  # layers_completed calls into THEIR sink = records in their ring (the ack bridge's flush target)
        )

    def set_sink(self, sink) -> None:
        self.records = 0
        if hasattr(sink, "layers_completed"):
            self._fn, self._obj, self._chan = None, sink, None
        elif callable(sink):
            self._fn, self._obj, self._chan = sink, None, None
        else:
            raise TypeError(f"layer-completion sink {sink!r}: neither callable nor a LayerCompletionSink")

    def set_channel(self, channel) -> None:
        self._fn, self._obj, self._chan = None, None, channel

    @property
    def connected(self) -> bool:
        return any(v is not None for v in (self._fn, self._obj, self._chan))

    def chunk_done(self, layers, slot: int, start: int, end: int, request_id: int) -> int:
        """Ack every layer of ``layers`` (global indices) for the chunk; returns the number of acks sent."""
        n = 0
        for g in layers:
            if self._fn is not None:
                self._fn(int(g), int(request_id))
            elif self._obj is not None:
                self._obj.layers_completed(int(g), int(g) + 1, int(slot), int(start), int(end))
                self.records += 1
            elif self._chan is not None:
                self._chan.inject(1)
            else:
                return 0
            n += 1
        return n


@dataclass
class DnijPortKv:
    """The runner's KV handle: THEIR caches (the model's private state) and OUR export (what is migrated)."""

    their: object  # tt/runners/adapter.DS41KvCaches
    export: object  # tt/v41/kv_export.V41KvExport
    cfg: object = None  # tt/v41/config.V41Config

    @property
    def layer_ids(self) -> list:
        return list(self.their.layer_ids)


class _FromRecord:
    """ctx.pending's marker for a restored chunk's entries (lean restore 3): nothing on the device to free yet."""

    @staticmethod
    def is_allocated() -> bool:
        return False


_FROM_RECORD = _FromRecord()


@dataclass
class _Chunk:
    """One computed chunk's export bookkeeping (the taps write while their model runs)."""

    slot: int
    start: int
    end: int
    exp: object
    pending: dict = field(default_factory=dict)  # source layer -> its tilized entries, waiting for its keys
    host_ent: dict = field(default_factory=dict)  # lean restore 3: source layer -> its record's chip-major entry halves
    host_key: dict = field(default_factory=dict)  # DNIJ_RESTORE_XK: source layer -> its record's keys in idx_chip_order
    done: dict = field(default_factory=dict)  # source layer -> (entries, keys) pairs written


class DnijPortRuntime:
    """OUR runner's runtime contract around THEIR ``DS41PrefillRuntime`` (``inner``); ``cfg`` our V41Config (the export's
    layer roles). See the module docstring."""

    def __init__(self, inner, cfg, *, settings_get=None, windows: str | None = None):
        self.inner, self.cfg = inner, cfg
        self.mesh_device = inner.mesh_device
        self.config = inner.config  # what the runner reads: is_first_rank / is_last_rank / use_trace / chunk_size / ...
        self.model = inner.model
        self.skip_mode = str(self.model.skip_mode)
        if settings_get is None:
            from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

            settings_get = settings.get
        bad = check_settings(settings_get)
        if settings_get("DECODER_SKIP") != self.skip_mode:
            bad.append(f"the model runs DECODER_SKIP={self.skip_mode}, the settings say {settings_get('DECODER_SKIP')}")
        if bad:
            raise ValueError("dnij port: " + "; ".join(bad))
        self.layer_ids = list(inner.layer_ids)
        self.num_layers = int(cfg.n_layers)  # the CONTRACT's layers: 40 acks a chunk, the table's layers
        if self.layer_ids != list(range(self.num_layers)):
            raise ValueError(
                f"dnij port: the contract needs every layer 0..{self.num_layers - 1} served, got {self.layer_ids}"
            )
        if int(self.config.first_layer_idx) != 0 or int(self.config.num_layers) != self.num_layers:
            raise ValueError(
                f"dnij port: single rank of layers [0, {self.num_layers}), got first {self.config.first_layer_idx} "
                f"num {self.config.num_layers}"
            )
        self.chunk_size, self.max_seq_len = int(self.config.chunk_size), int(self.config.max_seq_len)
        self.num_users = int(self.config.num_users)
        self.decoder_set = frozenset(getattr(self.model, "_decoder_set", ()) or ())
        self.sources = tuple(L for L in range(self.num_layers) if cfg.role(L).mode == "full")  # (2, 8, 14, 20)
        self.windows = windows or windows_mode()
        if self.windows not in WINDOW_MODES:
            raise ValueError(f"windows={self.windows!r}: expected one of {WINDOW_MODES}")
        self.writer = RmWriter(self.mesh_device, int(getattr(self.config, "sp_axis", 0)))
        self.acks = AckSink()
        self.ack_bridge = None  # ack_bridge.AckBridge under DNIJ_ACK_BRIDGE=1 with THEIR runner
        self._reuse_table = None
        self._ctx = None  # the computed chunk the taps export into (None: their compile / host loads: nothing)
        self._dec_from = {}  # slot -> the start of the burst's first chunk that ran the decoder (None: none yet)
        self.cone_checks: list = []  # (slot, end, decoder start, exact) per burst-last chunk under exact
        self.chunks = {"computed": 0, "empty": 0}
        self.export = export_mode()
        self.host_prefix = HostPrefix.configured(self)
        if self.host_prefix is not None:
            self.chunks["restored"] = 0
        self._owed: list = []  # chunks done but not yet synced / acked (DNIJ_ACK_COALESCE), in arrival order
        self._coalesce = int(os.environ.get(ENV_ACK_COALESCE, "0") or 0)
        self._ring = None
        if _env_on(ENV_RING_IDS):
            from models.demos.common.prefill.runners.host_ids import HostIdsReader, host_ids_path

            self._ring = HostIdsReader(host_ids_path(os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")))
        elif self._coalesce >= 2:
            raise ValueError(f"{ENV_ACK_COALESCE}={self._coalesce} needs {ENV_RING_IDS}=1 (it holds acks only while the ring shows the next chunk)")
        self.ackco = {"ring_hit": 0, "ring_miss": 0, "held": 0, "settles": 0, "max_owed": 0}
        if self._ring is not None or self._coalesce:
            logger.info(
                f"[dnij port] ackco: ring ids {'on' if self._ring is not None else 'off'} "
                f"(check {'on' if _env_on(ENV_RING_IDS_CHECK) else 'off'}), ack coalesce {self._coalesce}"
            )
        if self.export == "off":
            logger.warning(
                "[dnij port] DNIJ_EXPORT=off: OUR V41KvExport is NOT written (benchmark baseline; never serve)"
            )

        def _get(k):
            try:
                return settings_get(k)
            except Exception:  # a host test's stub settings: not every key
                return "?"

        logger.info(
            f"[dnij port] DECODER_SKIP={self.skip_mode} (bit 28 -> last: {self.skip_mode == 'exact'}), windows "
            f"{self.windows}, chunk {self.chunk_size}, max_seq {self.max_seq_len}, {self.num_users} slot(s), KV sources "
            f"{self.sources}, acks {self.num_layers} a chunk; their kv_contract is private, the table is OUR V41KvExport"
        )
        logger.info(  # 12-03: the resolved settings a timed run depends on (pytest falls back to ENGRAM_TABLE=mmap, DS41-245)
            f"[dnij port] resolved: ENGRAM_TABLE={_get('ENGRAM_TABLE')} POS_DYNAMIC={_get('POS_DYNAMIC')} "
            f"WINDOW_KV_KEEP={_get('WINDOW_KV_KEEP')} CKV_FORMAT={_get('CKV_FORMAT')} export={self.export} windows={self.windows} "
            f"V41_EXPORT_CP2={os.environ.get('V41_EXPORT_CP2', '') or 'off'} "
            f"V41_EXPORT_IDX_SHARD={os.environ.get('V41_EXPORT_IDX_SHARD', '') or 'default'} "
            f"V41_EXPORT_CP2_POSITIONS={os.environ.get('V41_EXPORT_CP2_POSITIONS', '') or 'default'}"
        )

    # ---- runner hooks ---------------------------------------------------------------------------------------------------
    def set_layer_completion_sink(self, sink) -> None:
        self.acks.set_sink(sink)
        if self.host_prefix is not None and hasattr(sink, "layers_completed") and self._reuse_table is None:
            # Their single-rank runner has no set_reuse_table call. Our callable-sink runner supplies its own table.
            from models.demos.common.prefill.runners.reuse_table import ReuseTable, shm_name

            self._reuse_table = ReuseTable(
                shm_name(os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")), self.num_users
            )
            atexit.register(self._reuse_table.close)
        if ack_bridge.enabled() and self.ack_bridge is None:
            if not hasattr(sink, "layers_completed"):
                raise ValueError(
                    "DNIJ_ACK_BRIDGE=1 needs THEIR runner's LayerCompletionSink; OUR runner's router owns the layer-ack "
                    "counter itself (the bridge would unlink it)"
                )
            self.ack_bridge = ack_bridge.start_from_env(self.num_layers)
            atexit.register(self.stop_ack_bridge)

    def stop_ack_bridge(self) -> None:
        """Idempotent; drains the ring, then unlinks the counter (ack_bridge.AckBridge.stop)."""
        if self.ack_bridge is not None:
            self.ack_bridge.stop()

    def _flush_ack_bridge(self) -> None:
        """Every ack so far into tt-d-gen's counter before the runner reads the next chunk (ack_bridge.AckBridge.flush:
        that read holds the GIL, so the bridge thread alone deadlocks -- T5 2026-12-03)."""
        if self.ack_bridge is not None:
            self.ack_bridge.flush(self.acks.records)
            self.ack_bridge.check()

    def set_layer_ack_channel(self, channel) -> None:
        self.acks.set_channel(channel)

    def set_d2h_ack_service(self, service) -> None:
        raise NotImplementedError("dnij port: layer acks go through the host sink only (PREFILL_LAYER_ACK_D2H unset)")

    def set_reuse_table(self, table) -> None:
        """DS41F-0152: cumulative actually restored leading tokens, published before acks."""
        self._reuse_table = table

    def _publish_reuse(self, slot: int) -> None:
        if self._reuse_table is not None:
            self._reuse_table.set(int(slot), self.host_prefix.reused.get(slot, 0) if self.host_prefix else 0)

    def flush_acks(self) -> None:
        self._settle()

    def _ring_ids(self, input_tensor, slot_word, start: int, end: int):
        """DNIJ_RING_IDS: this chunk's number in the engine's push order, with the adapter's ids memo set from the ring
        (adapter._host_ids then reads no device); None (memo untouched: the device read) if the ring lacks it."""
        if self._ring is None:
            return None
        n = self._ring.match(int(slot_word), int(start), int(end))
        e = None if n is None else self._ring.entry(n)
        g = getattr(self.inner, "geo", None)
        if e is None or (g is not None and int(e[3].size) != int(g.sp) * int(g.w)):
            self.ackco["ring_miss"] += 1
            return None
        self.ackco["ring_hit"] += 1
        if g is None:  # (CPU stubs: no geometry, no memo; the ring still paces the acks)
            return n
        import torch

        srv = torch.from_numpy(e[3].astype("int64")).reshape(int(g.sp), int(g.w))
        if _env_on(ENV_RING_IDS_CHECK):
            self.inner._ids_memo = None
            dev = self.inner._host_ids(input_tensor, start, end)  # the device read
            self.inner._ids_memo = (input_tensor, start, srv)
            got = self.inner._host_ids(input_tensor, start, end)
            if not torch.equal(dev, got):
                bad = int((dev != got).sum())
                raise RuntimeError(f"{ENV_RING_IDS_CHECK}: ring ids differ from the device at chunk [{start}, {end}) ({bad} ids)")
        self.inner._ids_memo = (input_tensor, start, srv)
        return n

    def _hold(self, n) -> bool:
        """DNIJ_ACK_COALESCE: keep this restored chunk's sync + acks owed (the engine has already written the next chunk)."""
        return (
            n is not None
            and self._coalesce >= 2
            and len(self._owed) < self._coalesce
            and self._ring is not None
            and self._ring.written(n + 1)
        )

    def _settle(self) -> None:
        """Every owed chunk: ONE mesh sync, each slot's reuse publish, then each chunk's layer acks in arrival order and its
        log line (the per-chunk format the hour tools parse; sync and ack time split evenly over the batch)."""
        owed = self._owed
        if not owed:
            return
        self._owed = []
        t1 = time.time()
        try:
            ttnn.synchronize_device(self.mesh_device)
        except BaseException:
            if self.host_prefix is not None:
                for slot in dict.fromkeys(o[0] for o in owed):
                    self.host_prefix.abort(slot)  # (no ack for device work that may not have landed)
            raise
        t2 = time.time()
        for slot in dict.fromkeys(o[0] for o in owed):
            self._publish_reuse(slot)  # before the acks: tt-d-gen reads it once the last chunk's acks are in
        ns = [self.acks.chunk_done(self._ack_layers(), slot, start, end, rid) for slot, start, end, rid, *_ in owed]
        self._flush_ack_bridge()
        t3 = time.time()
        k = len(owed)
        self.ackco["settles"] += 1
        self.ackco["max_owed"] = max(self.ackco["max_owed"], k)
        if self.ackco["settles"] % 1000 == 0 and (self._ring is not None or self._coalesce):
            logger.info(f"[dnij port] ackco stats {self.ackco}")  # (gates: ring_hit > 0, held > 0, ring_miss small)
        for i, ((slot, start, end, rid, restored, last, burst_last, t0, ti), n) in enumerate(zip(owed, ns)):
            self.chunks["restored" if restored else "computed"] += 1
            sync, ack = (t2 - t1) / k, (t3 - t2) / k
            logger.info(
                f"[dnij port] chunk [{start}, {end}) slot {slot} last={last} burst_last={burst_last} "
                f"restored={restored} in "
                f"{(ti - t0) + sync + ack:.3f} s (issue {ti - t0:.3f} + sync {sync:.3f} + {n} acks {ack:.3f})"
                + (f" [ackco {i + 1}/{k}]" if k > 1 else "")
            )

    def on_services_ready(self, kv) -> None:
        return None  # (their model has no trace islands)

    def release(self) -> None:
        return None

    def tail_hidden_row(self, tail_out, row: int):
        raise NotImplementedError("V4.1's first token comes from the ring's replay of the prompt tail (DS41F-0037)")

    def make_chunk_input(self, token_ids, start: int = 0):
        return self.inner.make_chunk_input(token_ids, start)

    # ---- migration hooks (OUR export) -----------------------------------------------------------------------------------
    def kv_migration_base_address(self, kv) -> int:
        return int(kv.export.swa.buffer_address())

    def kv_migration_stages(self, kv, first_layer_idx: int, num_my_layers: int):
        from models.demos.common.prefill.runners.migration import KvCacheStage

        return [KvCacheStage(self.kv_migration_base_address(kv), int(first_layer_idx), int(num_my_layers))]

    def build_kv_chunk_table(
        self, kv, path: str, *, first_layer_idx: int = 0, num_my_layers=None, stage_layouts=None, stage_layout=None
    ) -> str:
        assert int(first_layer_idx) == 0 and num_my_layers in (None, self.num_layers), (first_layer_idx, num_my_layers)
        return build_v41_kv_chunk_table(kv.export, self.cfg, self.mesh_device, path)

    # ---- warm-up --------------------------------------------------------------------------------------------------------
    def warm_kinds(self) -> list:
        """(start, end, last) of the chunks ``compile`` runs through the export path on slot 0: an encoder chunk, a full
        decoder chunk (window ring row (E - 128) % 256 = 128), and again an encoder chunk and a decoder chunk ending 128
        earlier (row 0). Each continued chunk follows the chunk before it (under DECODER_SKIP=off their model refuses a
        chunk whose window carry is not kept)."""
        c, m = self.chunk_size, self.max_seq_len
        enc, dec = (False, True) if self.skip_mode == "exact" else (None, None)
        if 2 * c <= m:
            return [(0, c, enc), (c, 2 * c, dec), (0, c, enc), (c, 2 * c - ALIGN, dec)]
        return [(0, c, dec), (0, c - ALIGN, dec)] if c > ALIGN else [(0, c, dec)]

    def compile(self, kv) -> None:
        t0 = time.time()
        self.inner.compile(kv.their)  # their chunk kinds (no export: no chunk context)
        for start, end, last in self.warm_kinds():
            ids = self.inner.make_chunk_input([0] * (end - start), start)
            self._compute(ids, kv, 0, start, end, last, None, warm=True)
            ttnn.deallocate(ids)
        ttnn.synchronize_device(self.mesh_device)
        kv.export.zero_all()
        self._dec_from.clear()
        ttnn.synchronize_device(self.mesh_device)
        logger.info(
            f"[dnij port] compiled (their kinds + {len(self.warm_kinds())} export kinds) in {time.time() - t0:.1f} s"
        )

    # ---- the engine contract --------------------------------------------------------------------------------------------
    def prefill_chunk(
        self,
        input_tensor,
        kv,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        metadata_msg=None,
        **_unused,
    ):
        self.inner._ids_memo = None  # (DNIJ_HOST_IDS_FAST: a chunk's engine-input read is memoized for this chunk only)
        self.inner._ids_memo_scope = True
        try:
            if d2h_service is not None:
                raise NotImplementedError("dnij port: no D2H acks (PREFILL_LAYER_ACK_D2H unset): the host sink acks")
            slot, burst_last, last = chunk_flags(slot_id, self.skip_mode)
            start, end = int(actual_start), int(actual_end)
            if not 0 <= slot < self.num_users:
                raise ValueError(f"slot word {int(slot_id):#x} -> slot {slot}, not in [0, {self.num_users})")
            if end <= start:
                self._settle()  # (owed acks first: arrival order)
                if self.host_prefix is not None:
                    self.host_prefix.flush(slot)  # (a deferred restored chunk's window work, before the slot moves on)
                    self.host_prefix.chain.pop(slot, None)
                    prior = self.host_prefix.active_end.pop(slot, None)
                    if start == 0 or prior != start:
                        self.host_prefix.reused.pop(slot, None)
                    self._publish_reuse(slot)
                return self._empty_chunk(input_tensor, slot, start, int(request_id))
            ring_n = self._ring_ids(input_tensor, slot_id, start, end)
            t0 = time.time()
            restored = False
            if self.host_prefix is None:
                self._compute(input_tensor, kv, slot, start, end, last, burst_last)
            else:
                restored = self.host_prefix.run(input_tensor, kv, slot, start, end, last, burst_last)
            t1 = time.time()
            self._owed.append((slot, start, end, int(request_id), restored, last, burst_last, t0, t1))
            if restored and self._hold(ring_n):
                self.ackco["held"] += 1
                return None  # (no sync, no acks yet: the next chunk is already pushed; _settle acks in order)
            self._settle()
            return None
        except Exception:
            if self._owed:  # (only chunks BEFORE this one can be owed here: this one is appended after its work, and
                # _settle empties the list before its sync) -- acked if a sync proves them, as before; else _settle aborts
                try:
                    self._settle()
                except Exception:
                    pass  # (_settle aborted their slots; the original error is the one to raise)
            if self.host_prefix is not None and "slot" in locals():
                self.host_prefix.abort(slot)
            raise
        finally:
            self.inner._ids_memo, self.inner._ids_memo_scope = None, False
            if metadata_msg is not None:  # (single rank: never forwarded; the runner hands it over, ours frees it)
                ttnn.deallocate(metadata_msg)

    def _ack_layers(self) -> range:
        first = int(self.config.first_layer_idx)
        return range(first, first + self.num_layers)

    def _empty_chunk(self, input_tensor, slot: int, start: int, request_id: int) -> None:
        """tt-d-gen decline_cuts_prefill: ONE empty chunk retires a declined burst -- nothing computed, exported or touched;
        every contract layer acknowledged (our runtime's _empty_chunk)."""
        if input_tensor is not None and not isinstance(input_tensor, list):
            ttnn.deallocate(input_tensor)  # (the chunk's H2D ids: a fresh tensor per chunk)
        n = self.acks.chunk_done(self._ack_layers(), slot, start, start, request_id)
        self._flush_ack_bridge()
        self.chunks["empty"] += 1
        logger.info(f"[dnij port] chunk [{start}, {start}) slot {slot} EMPTY (declined before compute): {n} acks only")
        return None

    def _compute(self, inp, kv, slot: int, start: int, end: int, last, burst_last, warm: bool = False) -> None:
        """Their chunk with the taps on, then the window export; no sync, no acks."""
        self._settle()  # (DNIJ_ACK_COALESCE: restored chunks owed before this one are synced and acked first)
        exp = kv.export
        if end % ALIGN:
            raise ValueError(
                f"chunk [{start}, {end}): a hand-over chunk ends on a multiple of {ALIGN} tokens (the migrated prefix S' is; "
                "the export's 128-row carry and their snapshot at cap = end need it)"
            )
        export = self.export == "on"
        if start == 0:
            if export:
                exp.zero_slot(slot)
            self._dec_from[slot] = None
        st = self.inner.state(kv.their, slot)
        self._install_taps(st, slot)
        skip, snap = model_chunk_mode(self.skip_mode, last)
        ctx = _Chunk(slot, start, end, exp)
        self._ctx = ctx if export else None  # (None: the taps return at once, as during their compile)
        try:
            self.inner.prefill_chunk(
                inp, kv.their, slot_id=slot, actual_start=start, actual_end=end, request_id=0, last=last
            )
        finally:
            self._ctx = None
        got = (bool(self.model._skip), bool(self.model._snap))  # (begin_chunk's view of this chunk)
        if got != (skip, snap):
            raise RuntimeError(f"dnij port: the model ran (skip, snap) = {got}, the port expected {(skip, snap)}")
        if export:
            self._check_entries(ctx)
            self._export_windows(st, slot, end, skip, snap, exp)
        if not skip and self._dec_from.get(slot) is None:
            self._dec_from[slot] = start
        if burst_last and self.skip_mode == "exact" and not warm:
            self._check_cone(slot, end)

    def _check_cone(self, slot: int, end: int) -> None:
        d = self._dec_from.get(slot)
        ok = cone_exact(end, d, CONE)
        if not ok:
            logger.warning(
                f"[dnij port] slot {slot}: burst ends at {end}, decoder started at {d}: fewer than {CONE} positions "
                "(a declined burst cut short, or tt-d-gen without pd_decoder_cone): its decoder windows are not exact"
            )
        self.cone_checks.append((int(slot), int(end), d, bool(ok)))

    # ---- entries / index keys -------------------------------------------------------------------------------------------
    def _install_taps(self, st, slot: int) -> None:
        """Wrap ``write`` of every KV source's two served caches of this slot's state (once per state)."""
        if getattr(st, "_dnij_taps", None) is not None:
            assert st._dnij_taps == slot, (st._dnij_taps, slot)
            return
        if set(st.compress) != set(self.sources):
            raise RuntimeError(f"dnij port: their KV sources {sorted(st.compress)} != the contract's {self.sources}")
        for i, cc in st.compress.items():
            for kind, cache in (("ckv", cc.ckv), ("key", cc.index_k)):
                if int(cache.ratio) != int(self.cfg.role(i).compress_ratio):
                    raise RuntimeError(
                        f"dnij port: layer {i} {kind} ratio {cache.ratio} != {self.cfg.role(i).compress_ratio}"
                    )
                orig = cache.write

                def tapped(rows_rm, start, end, table=True, idx=None, _orig=orig, _i=i, _kind=kind, _cache=cache):
                    _orig(rows_rm, start, end, table=table, idx=idx)
                    self._on_write(slot, _i, _kind, _cache, rows_rm, start, end, table, idx)

                cache.write = tapped
        st._dnij_taps = slot

    def _on_write(self, slot, layer, kind, cache, rows_rm, start, end, table, idx) -> None:
        ctx = self._ctx
        if ctx is None:  # their compile / a host load: nothing is exported
            return
        if idx is not None:
            raise RuntimeError("dnij port: a packed chunk's lane write (PACKED=on) is not exported")
        if not table:
            raise RuntimeError("dnij port: rows already in the attention table (CKV_FORMAT=bfp4_rows) are not exported")
        if self.host_prefix is not None:
            self.host_prefix.source(layer, kind, rows_rm)
        if int(slot) != ctx.slot or int(start) != ctx.start:
            raise RuntimeError(
                f"dnij port: a write of slot {slot} at {start} inside chunk slot {ctx.slot} at {ctx.start}"
            )
        exp, ratio = ctx.exp, int(cache.ratio)
        n, e0 = self.chunk_size // ratio, int(start) // ratio
        width = HEAD_DIM if kind == "ckv" else INDEX_HEAD_DIM
        if tuple(rows_rm.shape)[-2:] != (n, width):
            raise RuntimeError(
                f"dnij port: layer {layer} {kind} rows {tuple(rows_rm.shape)}, expected [.., {n}, {width}]"
            )
        if e0 + n > exp.max_seq_len // ratio:
            raise RuntimeError(
                f"dnij port: layer {layer} rows [{e0}, {e0 + n}) past the export ({exp.max_seq_len // ratio})"
            )
        if kind == "ckv":
            if layer in ctx.pending:
                raise RuntimeError(f"dnij port: layer {layer}: a second entries write before its keys")
            if layer in ctx.host_ent:  # lean restore 3: the entries come from the record (host-prepared halves)
                ctx.pending[layer] = _FROM_RECORD
                return
            ctx.pending[layer] = ttnn.to_layout(rows_rm, ttnn.TILE_LAYOUT)
            return
        rows_t = ctx.pending.pop(layer, None)
        if rows_t is None:
            raise RuntimeError(f"dnij port: layer {layer}: index keys before its entries")
        # DNIJ_RESTORE_XK (DS41F-0178 12-14): a restored chunk's keys from the record in the export's chip order -- the
        # natural rows_rm are then not tilized here; _write_keys_runs tilizes the reordered copy (the same rows) instead.
        hk = ctx.host_key.pop(layer, None) if rows_t is _FROM_RECORD else None
        k8 = None
        if hk is None:
            t = ttnn.to_layout(rows_rm, ttnn.TILE_LAYOUT)
            k8 = ttnn.typecast(t, ttnn.bfloat8_b)
            ttnn.deallocate(t)
        ent, idx_t = (exp.ent2, exp.idx2) if ratio == 2 else (exp.ent1, exp.idx1)
        if rows_t is _FROM_RECORD:
            _write_entry_halves(
                exp,
                self.writer,
                exp.ent_batch(slot, layer),
                e0,
                n,
                ctx.host_ent.pop(layer),
                k8,
                ratio=ratio,
                ent=ent,
                idx=idx_t,
                host_keys=hk,
            )
        else:
            _write_entry_rows(
                exp, self.writer, exp.ent_batch(slot, layer), e0, n, rows_t, k8, ratio=ratio, ent=ent, idx=idx_t
            )
            ttnn.deallocate(rows_t)
        if k8 is not None:
            ttnn.deallocate(k8)
        ctx.done[layer] = ctx.done.get(layer, 0) + 1

    def _check_entries(self, ctx: _Chunk) -> None:
        if ctx.pending:
            for t in ctx.pending.values():
                ttnn.deallocate(t)
            raise RuntimeError(f"dnij port: entries of layers {sorted(ctx.pending)} without their index keys")
        want = {L: 1 for L in self.sources}
        if ctx.done != want:
            raise RuntimeError(
                f"dnij port: chunk [{ctx.start}, {ctx.end}) slot {ctx.slot} exported (entries, keys) {ctx.done}, the contract "
                f"needs {want}: a write path bypassed TtServedRows.write (the acks would lie)"
            )

    # ---- windows --------------------------------------------------------------------------------------------------------
    def _export_windows_restored(self, st, slot: int, end: int, exp, xw: dict) -> None:
        """``_export_windows(st, slot, end, skip=True, snap=False)`` for a host-prefix RESTORED chunk (DS41F-0183 lean
        restore 2), its export input from the record instead of the device: ``xw`` holds, uploaded with the record, each
        window layer's 128-row carry (positions [end - 128, end): ("xs", layer), bf16 ROW_MAJOR) or, for csa layers under
        CP2, its chip-major halves (("xc", layer, half), [1, 1, 64, 512]) -- the bytes the old path makes on the device
        from their snapshot (slice -> TILE -> _chip_major -> slice -> ROW_MAJOR, all exact moves). Their snapshot is
        still rewritten (their private state) and must hold every row (it does after the ring load); the swa layers keep
        TILE + bfp8 + fill; the csa halves go straight to the writer's update_padded_kv_cache. Consumes ``xw``'s tensors.
        """
        row0 = (int(end) - SNAP) % RING
        half = RING // 2
        for i, rewrite in window_layers(self.layer_ids, self.decoder_set, True, False, self.windows):
            c = st.window[i]
            if rewrite:
                c.write_snapshot(int(end))
            if c.snap_cap != int(end):
                raise RuntimeError(f"dnij port: layer {i} snapshot at cap {c.snap_cap}, the chunk ends at {end}")
            if c.snap_missing is not None:
                raise RuntimeError(f"dnij port: restored layer {i} snapshot rows {c.snap_missing} not held")
            if self.cfg.role(i).mode == "swa":
                rows = xw.pop(("xs", i))
                carry = ttnn.to_layout(rows, ttnn.TILE_LAYOUT)
                ttnn.deallocate(rows)
                blk = ttnn.typecast(carry, ttnn.bfloat8_b)
                ttnn.deallocate(carry)
                ttnn.kv_cache.fill_cache_for_user_(exp.swa, blk, exp.swa_batch(slot, i), update_idx=row0)
                ttnn.deallocate(blk)
                continue
            b = exp.win_batch(slot, i)
            for h in range(2):
                t = xw.pop(("xc", i, h))
                row = h * half + row0 // 2
                piece = self.writer._piece_rows(64, row, int(exp.win.shape[2]))
                pieces = (
                    [t]
                    if piece == 64
                    else [ttnn.slice(t, [0, 0, j * piece, 0], [1, 1, (j + 1) * piece, 512]) for j in range(64 // piece)]
                )
                try:
                    self.writer._write_rm_pieces(exp.win, pieces, b, row)
                finally:
                    for p in pieces:
                        ttnn.deallocate(p)
                    if t.is_allocated():
                        ttnn.deallocate(t)
        if xw:
            raise RuntimeError(f"dnij port: restored window carries left over: {sorted(xw)}")

    def _export_windows(self, st, slot: int, end: int, skip: bool, snap: bool, exp) -> None:
        row0 = (int(end) - SNAP) % RING
        for i, rewrite in window_layers(self.layer_ids, self.decoder_set, skip, snap, self.windows):
            c = st.window[i]
            if rewrite:
                c.write_snapshot(int(end))  # (their _acks_only's call: the snapshot at cap from the layer's ring)
            if c.snap_cap != int(end):
                raise RuntimeError(f"dnij port: layer {i} snapshot at cap {c.snap_cap}, the chunk ends at {end}")
            if c.snap_missing is not None:
                logger.warning(f"[dnij port] slot {slot} layer {i}: snapshot rows {c.snap_missing} not held (zero)")
            rows = c.snap.slice_rows(0, SNAP)  # [1, 1, 128, 512] bf16 ROW_MAJOR, positions [end - 128, end) in order
            carry = ttnn.to_layout(rows, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rows)
            if self.cfg.role(i).mode == "swa":
                blk = ttnn.typecast(carry, ttnn.bfloat8_b)
                ttnn.kv_cache.fill_cache_for_user_(exp.swa, blk, exp.swa_batch(slot, i), update_idx=row0)
                ttnn.deallocate(blk)
            else:
                _write_window(exp, self.writer, carry, exp.win_batch(slot, i), row0)
            ttnn.deallocate(carry)
