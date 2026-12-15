# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tail-record stores of the prefix cache (P3h): where the carries of a prefill live between a ``snapshot`` and a ``restore`` (no ttnn import).

A record = what a resumed prefill needs besides the lane's KV pages: the carries of every layer (GDN state + conv history; QSA layers have none) and the PLE window, of every view of the backend, as they are after the chunk
that ends at the record position.  ``PrefixCache`` owns WHICH slot (``RecordArena``); a store owns the bytes:

    snapshot(binding, slot)   copy the running request's carries (``backend.states``) into ``slot``
    restore(binding, slot)    copy ``slot`` back into the carries of the request ``backend.begin`` just allocated (in place: the layer cores keep their references)

``HostRecordStore`` keeps torch clones (the lockstep harness and the toy tests: bit-exact by construction).  ``DeviceRecordStore`` is the same two calls over per-slot ordinary DRAM tensors and ``ttnn.copy``: every slot
is allocated ONCE, by ``prepare`` after the first (warmup) prefill, before any trace capture (D-177), and nothing is allocated per request except the PLE window a restore hands the new request (a request temporary, like ``zero_state``).
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass


class HostRecordStore:
    def __init__(self, backend):
        self.backend, self.slots = backend, {}

    def snapshot(self, binding, slot: int) -> None:
        self.slots[slot] = [
            (
                [None if c is None else c.clone() for c in st.carries],
                None if st.ple_carry is None else st.ple_carry.clone(),
            )
            for st in self.backend.states
        ]

    def restore(self, binding, slot: int) -> None:
        rec = self.slots[slot]
        if len(rec) != len(self.backend.states):
            raise ValueError(f"record of {len(rec)} views restored into {len(self.backend.states)}")
        for st, (carries, ple) in zip(self.backend.states, rec):
            for c, r in zip(st.carries, carries):
                if c is not None:
                    c.copy_(r)  # in place: the layers hold the carry tensors they were given
            st.ple_carry = None if ple is None else ple.clone()


def _flat(c) -> list:
    """The tensors of one layer's carry: a GDN ``gdn_prefill.Carry`` (state, history), a bare tensor (toy tests), or nothing (a QSA layer)."""
    if c is None:
        return []
    return [getattr(c, f.name) for f in fields(c)] if is_dataclass(c) else [c]


class DeviceRecordStore:
    def __init__(self, backend, slots: int, copy=None, clone=None, free=None, draft=None):
        """``copy(src, dst)`` / ``clone(t)`` (a NEW tensor of the same shape / dtype / layout / memory config, contents irrelevant) / ``free(t)``: default ``ttnn.copy`` / ``zeros_like`` / ``deallocate``; the host tests pass torch twins.
        ``draft`` (default None = off, nothing changes): a ``draft.carry.DraftCarry``; its ``prepare`` / ``snapshot`` / ``restore`` run beside the carries' (the draft ring of the lane rides in the same record slot).
        """
        if copy is None:
            import ttnn

            copy, free = ttnn.copy, ttnn.deallocate
            clone = lambda t: ttnn.zeros_like(t, memory_config=t.memory_config())  # noqa: E731
        self.backend, self.n, self.copy, self.clone, self.free = backend, int(slots), copy, clone, free
        self.draft = draft
        self.slots: list | None = None  # slot -> per view ([[tensors of layer l]], PLE window | None)

    def prepare(self) -> None:
        """Allocate every slot from the shapes of the carries the backend holds NOW (a finished prefill: its last chunk's carries and PLE window are exactly what ``snapshot`` will copy), then warm the programs with one
        snapshot + restore of slot 0 (it holds nothing until a request binds it; the carries it touches are the finished request's).  Once; call it before the first capture.
        """
        if self.slots is not None:
            raise RuntimeError("DeviceRecordStore.prepare: already prepared")
        if not self.backend.states:
            raise RuntimeError("DeviceRecordStore.prepare: run one prefill first (the shapes come from its carries)")
        self.slots = [
            [
                (
                    [[self.clone(t) for t in _flat(c)] for c in st.carries],
                    None if st.ple_carry is None else self.clone(st.ple_carry),
                )
                for st in self.backend.states
            ]
            for _ in range(self.n)
        ]
        if self.draft is not None:
            self.draft.prepare(self.n)
        # one round trip now: the copy / fill programs compile here, not under the first request after a capture
        self.snapshot(None, 0)
        self.restore(None, 0)

    def _slot(self, slot: int) -> list:
        if self.slots is None:
            raise RuntimeError("DeviceRecordStore: prepare() was not called")
        return self.slots[slot]

    def snapshot(self, binding, slot: int) -> None:
        for st, (tensors, ple) in zip(self.backend.states, self._slot(slot)):
            for c, dst in zip(st.carries, tensors):
                for t, d in zip(_flat(c), dst):
                    self.copy(t, d)
            if ple is not None:
                self.copy(st.ple_carry, ple)
        if (
            self.draft is not None and binding is not None
        ):  # prepare's warm-up round trip has no binding (no lane): DraftCarry.prepare warms the draft programs itself
            self.draft.snapshot(binding, slot)

    def restore(self, binding, slot: int) -> None:
        rec = self._slot(slot)
        if len(rec) != len(self.backend.states):
            raise ValueError(f"record of {len(rec)} views restored into {len(self.backend.states)}")
        for st, (tensors, ple) in zip(self.backend.states, rec):
            for c, src in zip(st.carries, tensors):
                for t, r in zip(_flat(c), src):
                    self.copy(r, t)  # in place: the layers hold the carry tensors they were given
            if ple is not None:
                if st.ple_carry is not None and getattr(self.backend, "pool", None) is not None:
                    self.copy(
                        ple, st.ple_carry
                    )  # D-628: the PLE carry is the POOLED tensor (allocated once, before the captures; the next request's reset copies zeros into it): refilled in place, never replaced or freed
                    continue
                old, st.ple_carry = st.ple_carry, self.clone(ple)
                self.copy(ple, st.ple_carry)
                if old is not None:
                    self.free(old)
        if self.draft is not None and binding is not None:
            self.draft.restore(binding, slot)
