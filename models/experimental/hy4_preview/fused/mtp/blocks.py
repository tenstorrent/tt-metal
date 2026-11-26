# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verify blocks on fused/model/decode_model.py DecodeModel as it is (MTP.md 4e step 1): several rows of a pass run
consecutive positions of ONE conversation. No kernel and no file of the model is changed; this module is what the
host has to do around it.

What the model's own programs already do for a block:
  the append    every layer's P1 writes each row's latent row (and a full layer its index key) at the row's own
                position through the row's FRAME TABLE (fused/kv_store), so rows with equal tables write
                consecutive rows of one conversation; rows of one 32-row key block are patched into ONE read of the
                block (layer_attn kernels/attn_key_rows.hpp)
  the selection the scan masks each row at its own visible length (position + 1), the cut writes each row's own
                table, the row reader reads through the row's frame table
  the order     a chip's append has drained before its P1 ends and the readers start in P2, so row j reads what
                rows 0 .. j of the same pass wrote

What the host writes (``Blocks``):
  the frame tables   four tensors (the latent append's, the key append's, sparse_mla's row reader's, the scan's key
                     reader's): the same table in every row of a group. The two readers take frame tables only
                     behind their switches (HY4_SM_FRAMES / HY4_SCAN_FRAMES, off by default): ``frame_readers()``
                     turns them on around the model's construction.
  the positions      DecodeModel.step wants a row's position to be the row's own next one (one conversation a row):
                     ``Blocks.step`` sets the rows' next positions from the plan before the pass.
  the scan's rank    with frame tables the scan's key reader takes the layer's slot step from ``rank``, and
                     Stack.selection_programs passes ``slots`` only: every full layer would scan the keys of rank 0.
                     ``Blocks`` wraps the Scan's descriptor so that the rank follows the slots (the one-line change
                     for fused/model/program.py is in the notes).
"""

from __future__ import annotations

from contextlib import contextmanager

import ttnn
from models.experimental.hy4_preview.fused.mtp import plan as P


@contextmanager
def frame_readers():
    """Every SparseMla and Scan built inside reads through frame tables (identity tables until ``Blocks.bind``)."""
    from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc
    from models.experimental.hy4_preview.fused.sparse_mla import op as sm_op

    before = sm_op.FRAMES_DEFAULT, isc.FRAMES_DEFAULT
    sm_op.FRAMES_DEFAULT = isc.FRAMES_DEFAULT = True
    try:
        yield
    finally:
        sm_op.FRAMES_DEFAULT, isc.FRAMES_DEFAULT = before


class Blocks:
    """``model``: a DecodeModel built inside ``frame_readers()``, before its first step."""

    def __init__(self, model, rank_fix=True):
        """rank_fix=False (a measurement only): the scan's descriptors as Stack.selection_programs builds them, every
        full layer on the keys of rank 0."""
        self.model, st = model, model.st
        self.st = st
        a, af, scan = st.a, st.af, st.scan
        self.slots = list(range(model.rows))
        # (a model built outside frame_readers(): the readers' slot arithmetic, row r on slot r only; for the
        # like-for-like time of a pass without the readers' frame tables)
        self.framed = a.sm.frame_tables is not None
        if not self.framed:
            assert scan.frame_tables is None
            return
        assert scan.frame_tables is not None, "build the model in frame_readers()"
        assert model.programs is None, "before the model's first step (the scan's descriptors are built there)"
        self.latent, self.keys = a.append_geometry(), af.key_geometry
        assert a.sm.geometry == self.latent and scan.geometry == self.keys, "the readers' stores are the appends'"
        assert af.frames is a.frames
        full, plain = st.full_layers, scan.descriptor

        def descriptor(slots=None, rank=None):
            if rank is None and slots is not None:
                rank = slots[0] % full  # (Stack.selection_programs: slots[u] = u * full_layers + the layer's rank)
                assert list(slots) == [u * full + rank for u in range(len(slots))], slots
            return plain(slots=slots, rank=rank)

        if rank_fix:
            scan.descriptor = descriptor

    def bind(self, slots) -> None:
        """slots[r]: the store slot (a conversation's rows: user ``slots[r]`` of the slot-major stores) row r appends
        to and reads. Rows of a group get the same slot. In place: four L1 tensors."""
        st, n = self.st, self.model.rows
        assert len(slots) == n and all(0 <= s < n for s in slots), slots
        if not self.framed:
            assert list(slots) == list(range(n)), "without the readers' frame tables row r is on slot r"
            return
        latent = [self.latent.identity_table(s) for s in slots]
        keys = [self.keys.identity_table(s) for s in slots]
        st.a.set_frames(latent)  # the latent append (both program sets: one tensor)
        st.af.set_key_frames(keys)  # the key append of the full layers
        st.a.sm.set_frames(latent)  # sparse_mla's row reader
        st.scan.set_frames(keys)  # the scan's key reader
        ttnn.synchronize_device(self.model.mesh)
        self.slots = list(slots)

    def bind_layout(self, layout: P.Layout, group_slots) -> None:
        """Group g of the layout on store slot group_slots[g]; rows behind the last group keep a slot of their own
        that no group uses (they idle)."""
        used, free = set(group_slots), [s for s in range(self.model.rows) if s not in set(group_slots)]
        assert len(used) == len(group_slots), "one conversation a group"
        slots = []
        for g in layout.binding():
            slots.append(group_slots[g] if g is not None and g < len(group_slots) else free.pop())
        self.bind(slots)

    def check(self, plan: P.PassPlan) -> None:
        """Two rows of a pass at one position of one conversation would be patched into the same key row (the key
        writer's status 0xDE): refused here."""
        seen = set()
        for r, row in enumerate(plan.rows):
            if row.token is not None:
                key = (self.slots[r], row.position)
                assert key not in seen, f"row {r}: position {row.position} of slot {self.slots[r]} twice in a pass"
                seen.add(key)

    def step(self, plan: P.PassPlan, probe=None, want_logits=False):
        """One pass of the model on the plan's rows. Returns the greedy ids, one per row (None: idle), and with
        want_logits the pass's logits."""
        model = self.model
        self.check(plan)
        tokens, positions = plan.tokens(), [0 if r.token is None else r.position for r in plan.rows]
        for r, row in enumerate(plan.rows):
            if row.token is not None:
                model._next[r] = row.position  # (the model's own bookkeeping is one conversation a row)
        if probe is not None:
            ids = model.step_probed(tokens, positions, after=probe)
            return (ids, model.read_logits()) if want_logits else ids
        return model.step(tokens, positions, want_logits=want_logits)
