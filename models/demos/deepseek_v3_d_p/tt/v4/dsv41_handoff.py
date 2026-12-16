# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU logical cache publication for V4.1 Flash prefill (Frozen 554541d6bae, decode replay)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink

from .dsv41_chunks import PrefillReplayChunk
from .dsv41_packing import PackedPrefill, PrefillSegment
from .dsv41_roles import PrefillRole, prefill_roles
from .dsv41_window import WindowCache


@dataclass(frozen=True)
class HistoryRows:
    """One KV vector and one served index record per absolute group start."""

    positions: range
    kv: torch.Tensor
    index: torch.Tensor


@dataclass(frozen=True)
class LayerRows:
    window: torch.Tensor | None
    history: HistoryRows | None


class PrefillHandoff:
    """Serialize forwards. The producer supplies only computed rows, in layer then segment order.

    History views are borrowed read-only. A new write replaces the visible suffix,
    preserving protected prefix rows. Decoder re-index layers borrow only the head's
    index records. Window snapshots are independent copies at the last computed end.
    """

    def __init__(self, text_config: Mapping[str, object]) -> None:
        self._roles = prefill_roles(text_config)
        self._depth = text_config["num_hidden_layers"]
        self._windows = {r.layer_id: WindowCache() for r in self._roles if not r.kv_only}
        self._sources = {r.layer_id: r.kv_source for r in self._roles if r.kv_source is not None}
        head = self._roles[-1].layer_id
        self._index_sources = self._sources | {i: head for i in text_config["index_source_layer_ids"] if i > head}
        self._history: dict[tuple[int, int], HistoryRows] = {}

    def snapshot(self, slot: int, layer: int) -> torch.Tensor:
        return self._windows[layer].snapshot(slot)

    def compressed_kv(self, slot: int, layer: int) -> torch.Tensor:
        return self._history[slot, self._sources[layer]].kv

    def index_rows(self, slot: int, layer: int) -> torch.Tensor:
        return self._history[slot, self._index_sources[layer]].index

    def _write(self, role: PrefillRole, replay: PrefillReplayChunk, rows: LayerRows) -> None:
        layer, slot = role.layer_id, replay.chunk.slot_id
        if (rows.window is None) != role.kv_only:
            raise ValueError(f"Expected window KV only for encoder layers, got layer {layer}")
        if rows.window is not None:
            self._windows[layer].update(replay, rows.window)

        writes = replay.history_writes(role.compress_ratio) if role.writes_compressed_kv else None
        new = rows.history
        if not writes:
            if new is not None:
                raise ValueError(f"Unexpected history write for layer {layer}")
            return
        if new is None or new.positions != writes:
            raise ValueError(f"Expected layer {layer} history at {writes}")
        if (
            new.kv.device.type != "cpu"
            or not new.kv.is_floating_point()
            or new.kv.shape != (len(writes), 512)
            or new.index.device.type != "cpu"
            or new.index.dtype != torch.uint8
            or new.index.shape != (len(writes), 192)
        ):
            raise ValueError("Expected CPU floating KV and served uint8 index records")
        start = writes.start // role.compress_ratio
        old = self._history.get((slot, layer))
        if start:
            if old is None or len(old.positions) < start or old.kv.dtype != new.kv.dtype:
                raise ValueError(f"Missing or incompatible history before {writes.start}")
            kv = torch.cat((old.kv[:start], new.kv))
            index = torch.cat((old.index[:start], new.index))
        else:
            kv, index = new.kv.clone(), new.index.clone()
        self._history[slot, layer] = HistoryRows(range(0, writes.stop, role.compress_ratio), kv, index)

    @torch.no_grad()
    def publish(
        self,
        batch: PackedPrefill,
        produce: Callable[[PrefillRole, PrefillReplayChunk], LayerRows],
        sink: LayerCompletionSink,
    ) -> None:
        """Publish complete blocks. Acknowledge original engine bounds, including tail-only slots.

        As in Frozen tt/runners/adapter.py prefill_packed, a failure propagates
        without issuing further completions. Discard participating slots on
        failure so a continuation cannot read partially published state.
        Already completed slots remain valid. Transport recovery (including
        whether to report chunk_failed and drain) belongs to the serving runtime.
        """
        active = [segment.replay for _, segment in batch.capped_segments()]
        chunks = [s.replay.chunk for s in batch.segments]
        pending = {c.slot_id for c in chunks}
        try:
            for segment in batch.segments:
                self._preflight(segment)
            for layer in range(self._depth):
                if layer < len(self._roles):
                    role = self._roles[layer]
                    for replay in active:
                        if role.kv_only and not replay.history_writes(role.compress_ratio):
                            continue
                        self._write(role, replay, produce(role, replay))
                for c in chunks:
                    sink.layers_completed(layer, layer + 1, c.slot_id, c.actual_start, c.actual_end)
                    if layer + 1 == self._depth:
                        pending.remove(c.slot_id)
        except Exception:
            for slot in pending:
                self._invalidate(slot)
            raise

    def _invalidate(self, slot: int) -> None:
        for window in self._windows.values():
            window.invalidate(slot)
        for role in self._roles:
            self._history.pop((slot, role.layer_id), None)

    def _preflight(self, segment: PrefillSegment) -> None:
        replay = segment.replay
        slot = replay.chunk.slot_id
        required = replay.cached_prefix
        if segment.cap <= replay.chunk.actual_start:
            # Tail-only segments never reach the producer. They must already
            # have the state served at cap, or start with no state at cap zero.
            if not segment.cap:
                self._invalidate(slot)
                return
            if not all(window.has_snapshot(slot, segment.cap) for window in self._windows.values()):
                raise ValueError(f"Missing slot {slot} snapshot at cap {segment.cap}")
            required = max(required, segment.cap)
        if required:
            for role in self._roles:
                if role.writes_compressed_kv:
                    old = self._history.get((slot, role.layer_id))
                    if old is None or old.positions.stop < required:
                        raise ValueError("Missing cached prefix")
