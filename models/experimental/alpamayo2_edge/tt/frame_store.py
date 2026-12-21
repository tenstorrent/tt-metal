# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Image tokens of a stream's frames, kept on device from one prompt to the next.

A stream's prompts list each camera's frames at fixed offsets from its newest one, so a frame comes back in later
prompts, not only in the next one: at offsets of 0, 0.1, 0.5, 1 and 2 s, a frame first listed as the newest is
listed again 0.1, 0.5, 1 and 2 s later. A caller that names each frame with a key (for example its camera and capture
time) lets the prefill encode only the frames the store does not hold, as long as the store keeps its shape
(``StoreShape``); the rest of the prompt's image tokens come from the store.

The store has a fixed number of slots, at least one per frame of a prompt, each the largest frame's tokens in whole
tiles. A new frame takes a slot no frame has taken yet, else the slot of the frame stored longest ago that the prompt
does not list, so a prompt never overwrites a frame it reads. A store with a slot per frame that comes in over the
longest offset keeps every frame a later prompt lists, as long as each prompt brings in only frames newer than the
ones it holds.
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile

# One key per frame of a prompt, in the prompt's order, equal only for equal frames.
FrameKeys = Sequence[Hashable]

# paged_fill_cache reads the slot table as one page of whole 32-byte words: 8 int32.
SLOT_TABLE_ALIGNMENT = 8


class StoreShape(NamedTuple):
    slots: int
    slot_rows: int


def store_shape(frame_tokens: Sequence[int], capacity: int) -> StoreShape:
    """The store of ``capacity`` slots for a prompt of frames with ``frame_tokens`` tokens: at least a slot per frame,
    each the largest frame's tokens in whole tiles, as ``paged_fill_cache`` writes them."""
    return StoreShape(max(capacity, len(frame_tokens)), round_up_to_tile(max(frame_tokens)))


@dataclass(frozen=True)
class SlotPlan:
    """Where a keyed prompt's frames are in the store once its new frames are written. Valid only against the
    store state it was planned from (``generation``)."""

    shape: StoreShape
    new_frames: tuple[int, ...]  # the frames to encode and store, as indices into the prompt's frames, in order
    frame_slots: tuple[int, ...]  # each frame's slot
    slot_keys: dict[int, Hashable]  # the key each slot holds, in the order the slots were written
    generation: int  # FrameSlots.generation when planned

    def first_row(self, frame: int) -> int:
        """The first row of ``frame``'s slot in ``FrameStore.flat``."""
        return self.frame_slots[frame] * self.shape.slot_rows

    def write_rows(self, tower_rows: Mapping[int, torch.Tensor]) -> torch.Tensor:
        """``[len(new_frames) * slot_rows]``: each new frame's rows ``tower_rows[frame]`` padded to a slot, in
        ``new_frames`` order, as ``FrameStore.write`` takes them. The padding takes row 0; the store never
        serves it."""
        rows = torch.zeros(len(self.new_frames), self.shape.slot_rows, dtype=torch.int64)
        for i, frame in enumerate(self.new_frames):
            rows[i, : len(tower_rows[frame])] = tower_rows[frame]
        return rows.flatten()

    def host_slot_table(self) -> ttnn.Tensor:
        """The new frames' slots as the int32 page table ``[1, width]`` of ``paged_fill_cache``, ``width`` in
        whole ``SLOT_TABLE_ALIGNMENT``; the entries past the slots are never read."""
        slots = [self.frame_slots[frame] for frame in self.new_frames]
        width = -(-len(slots) // SLOT_TABLE_ALIGNMENT) * SLOT_TABLE_ALIGNMENT
        table = torch.zeros(1, width, dtype=torch.int32)
        table[0, : len(slots)] = torch.tensor(slots, dtype=torch.int32)
        return ttnn.from_torch(table, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)


class FrameSlots:
    """The host side of the store of ``capacity`` slots: its shape and the key each slot holds.

    A prompt is planned (``plan``, which changes nothing). ``prepare`` takes the plan before the prefill that
    writes its new frames and forgets the slots they overwrite, so a prefill that never runs leaves no key on a
    slot it may have written; ``record`` takes it once that prefill is queued. Each change moves ``generation``
    on, which makes any earlier plan stale.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.shape: StoreShape | None = None
        # In the order the slots were written, oldest first.
        self.slot_keys: dict[int, Hashable] = {}
        self.generation = 0

    def plan(self, frame_keys: FrameKeys, frame_tokens: Sequence[int]) -> SlotPlan:
        """Where the frames ``frame_keys`` names, with ``frame_tokens`` tokens each, go. A store of another shape
        starts empty.

        Raises:
            ValueError: No frames, a key per frame missing, or two frames with one key.
        """
        if not frame_tokens:
            raise ValueError("a keyed prompt needs at least one frame")
        if len(frame_keys) != len(frame_tokens):
            raise ValueError(f"{len(frame_keys)} frame keys for {len(frame_tokens)} frames")
        if len(set(frame_keys)) != len(frame_keys):
            raise ValueError("every frame of a prompt needs its own key")
        shape = store_shape(frame_tokens, self.capacity)
        held = self.slot_keys if shape == self.shape else {}
        slot_of = {key: slot for slot, key in held.items()}
        listed = set(frame_keys)
        # There are at least as many slots as frames, so every new frame finds one.
        free = [slot for slot in range(shape.slots) if slot not in held]
        free += [slot for slot, key in held.items() if key not in listed]
        slot_keys = dict(held)
        new_frames, frame_slots = [], []
        for frame, key in enumerate(frame_keys):
            if key not in slot_of:
                slot = free.pop(0)
                slot_of[key] = slot
                # Last in the order: the slot was written now.
                slot_keys.pop(slot, None)
                slot_keys[slot] = key
                new_frames.append(frame)
            frame_slots.append(slot_of[key])
        return SlotPlan(shape, tuple(new_frames), tuple(frame_slots), slot_keys, self.generation)

    def check(self, plan: SlotPlan):
        """Raises ValueError if ``plan`` predates the last change."""
        if plan.generation != self.generation:
            raise ValueError("the slot plan predates the store's last change; plan the prompt again")

    def prepare(self, plan: SlotPlan):
        self.check(plan)
        if plan.shape != self.shape:
            self.shape, self.slot_keys = plan.shape, {}
        for frame in plan.new_frames:
            self.slot_keys.pop(plan.frame_slots[frame], None)
        self.generation += 1

    def record(self, plan: SlotPlan):
        self.slot_keys = dict(plan.slot_keys)
        self.generation += 1

    def reset(self):
        self.shape, self.slot_keys = None, {}
        self.generation += 1


class FrameStore:
    """The store: a device tensor ``[slots, 1, slot_rows, hidden]`` of bf16 tiles in DRAM, and its slots on the
    host (``FrameSlots``). The tensor is laid out as ``paged_fill_cache``'s paged cache, one block per slot and
    one head, so ``write`` puts a frame's tokens in any slot.
    """

    def __init__(self, device, hidden: int, capacity: int):
        self.device = device
        self.hidden = hidden
        self.slots = FrameSlots(capacity)
        self.tensor = None
        self.shape: StoreShape | None = None  # the tensor's

    def plan(self, frame_keys: FrameKeys, frame_tokens: Sequence[int]) -> SlotPlan:
        """``FrameSlots.plan``."""
        return self.slots.plan(frame_keys, frame_tokens)

    def held_keys(self) -> frozenset:
        """The keys of the frames the store holds."""
        return frozenset(self.slots.slot_keys.values())

    def check(self, plan: SlotPlan):
        """``FrameSlots.check``: raises ValueError on a stale plan."""
        self.slots.check(plan)

    def prepare(self, plan: SlotPlan):
        """Readies the store for the prefill that writes ``plan``'s new frames: the slots they overwrite forgotten
        (``FrameSlots``), and a tensor of the plan's shape.

        Raises:
            ValueError: A stale plan, before any change.
        """
        # First, so a failed allocation leaves no key on a slot of the tensor it replaces.
        self.slots.prepare(plan)
        if plan.shape != self.shape:
            self._free_tensor()
            self.tensor = ttnn.from_torch(
                torch.zeros(plan.shape.slots, 1, plan.shape.slot_rows, self.hidden),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.shape = plan.shape

    def record(self, plan: SlotPlan):
        """Records the keys the store holds once the prefill that writes ``plan``'s new frames is queued."""
        self.slots.record(plan)

    def flat(self) -> ttnn.Tensor:
        """Every slot's rows one after another, ``[1, 1, slots * slot_rows, hidden]``, a view of the store."""
        slots, slot_rows = self.shape
        return ttnn.view(self.tensor, (1, 1, slots * slot_rows, self.hidden))

    def write(self, tokens: ttnn.Tensor, slot_table: ttnn.Tensor):
        """Writes ``tokens`` ``[1, 1, k * slot_rows, hidden]``, k frames of a slot each, to the slots
        ``slot_table`` (``SlotPlan.host_slot_table``) names, in place."""
        ttnn.experimental.paged_fill_cache(self.tensor, tokens, slot_table)

    def release(self):
        """Frees the device tensor and forgets every slot."""
        self._free_tensor()
        self.slots.reset()

    def _free_tensor(self):
        if self.tensor is not None:
            ttnn.deallocate(self.tensor)
        self.tensor = self.shape = None
