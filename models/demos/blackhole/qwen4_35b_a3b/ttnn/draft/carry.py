# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache record carry of the draft ring (K-E phase 2; G-E3): the draft's K / V ring of a lane (2048 tokens x 5 layers x 5120 B ~ 10.6 MB) rides in the tail record next to the GDN carries and the PLE window.

``DraftCarry(drafter)`` is the ``snapshot(binding, slot)`` / ``restore(binding, slot)`` half ``prefill.records.DeviceRecordStore(..., draft=...)`` forwards to (no ttnn import here; the drafter owns the ops):

    prepare(slots)         allocate every slot's ``LaneRecord`` ONCE (before any capture)
    snapshot(binding, s)   lane ``binding.user``'s ring image + DLEN + lo -> slot s (one DM program per kv head)
    restore(binding, s)    slot s -> lane ``binding.user``'s rings (every rank of every kv head); the lane resumes at the record's DLEN

A hit whose record was never snapshotted (an arena slot the draft did not exist for) is the COLD fallback: ``cold(binding, p0)`` = an empty ring that starts at ``p0`` (``Drafter.start_lane(u, p0, None)``).
"""

from __future__ import annotations


class DraftCarry:
    def __init__(self, drafter):
        self.drafter, self.slots = drafter, None
        self.has: set = set()  # slots holding a snapshot

    def prepare(self, slots: int) -> None:
        if self.slots is not None:
            raise RuntimeError("DraftCarry.prepare: already prepared")
        self.slots = [self.drafter.alloc_record() for _ in range(int(slots))]
        # warm the copy programs before any capture: a snapshot + restore of lane 0 into slot 0 is a no-op round trip (the record is not marked as held)
        self.drafter.snapshot_lane(0, into=self.slots[0])
        self.drafter.restore_lane(0, self.slots[0])

    def _slot(self, slot: int):
        if self.slots is None:
            raise RuntimeError("DraftCarry: prepare() was not called")
        return self.slots[slot]

    def snapshot(self, binding, slot: int) -> None:
        self.drafter.snapshot_lane(binding.user, into=self._slot(slot))
        self.has.add(slot)

    def restore(self, binding, slot: int) -> None:
        if slot not in self.has:
            raise KeyError(f"DraftCarry: slot {slot} holds no draft record (cold miss: use cold())")
        self.drafter.restore_lane(binding.user, self._slot(slot))

    def cold(self, binding, p0: int) -> None:
        self.drafter.start_lane(binding.user, p0, None)

    def drop(self, slot: int) -> None:
        self.has.discard(slot)
