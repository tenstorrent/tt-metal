# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tail-record stores of the prefix cache (P3h): where the carries of a prefill live between a ``snapshot`` and a ``restore`` (no ttnn import).

A record = what a resumed prefill needs besides the lane's KV pages: the carries of every layer (GDN state + conv history; QSA layers have none) and the PLE window, of every view of the backend, as they are after the chunk
that ends at the record position.  ``PrefixCache`` owns WHICH slot (``RecordArena``); a store owns the bytes:

    snapshot(binding, slot)   copy the running request's carries (``backend.states``) into ``slot``
    restore(binding, slot)    copy ``slot`` back into the carries of the request ``backend.begin`` just allocated (in place: the layer cores keep their references)

``HostRecordStore`` keeps torch clones (the lockstep harness and the toy tests: bit-exact by construction).  The device store (``DeviceRecordStore``, P3h-4) is the same two calls over per-slot ordinary tensors and
``ttnn.copy``, built before the first trace capture.
"""

from __future__ import annotations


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
