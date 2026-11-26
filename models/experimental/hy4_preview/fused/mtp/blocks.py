# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verify blocks on fused/model/decode_model.py DecodeModel(tables=True) as it is (MTP.md 4e step 1): several rows
of a pass run consecutive positions of ONE conversation. No kernel and no file of the model is changed.

What the model's own programs do for a block:
  the append    every layer's P1 writes each row's latent row (and a full layer its index key) at the row's own
                position through the row's FRAME TABLE (fused/kv_store), so rows with equal tables write
                consecutive rows of one conversation; rows of one 32-row key block are patched into ONE read of the
                block (layer_attn kernels/attn_key_rows.hpp)
  the selection the scan masks each row at its own visible length (position + 1), the cut writes each row's own
                table, the row reader reads through the row's frame table
  the order     a chip's append has drained before its P1 ends and the readers start in P2, so row j reads what
                rows 0 .. j of the same pass wrote

What the model's interface gives (used here): ``tables=True`` (the readers, both appends and the scan through frame
tables), ``identity_frames`` / its two ``Store`` objects (a conversation's pool frames and a table from them),
``table_tensors`` (the four L1 tensors), ``bind_row(row, position)`` (a row's next position).

What it does not give, and ``Blocks`` does by hand:
  one conversation on several rows   ``DecodeModel.set_tables`` asserts "a frame is in two rows' tables" (one row a
                conversation). ``Blocks.bind`` writes the same four tensors from the same Store tables without that
                assertion when rows share frames (and calls set_tables itself when none do).
  a block's positions                the model's bookkeeping is one next position a ROW: ``Blocks.step`` calls
                bind_row for every row of the plan before the pass (row j of a block at P + j).
"""

from __future__ import annotations

import ttnn
from models.experimental.hy4_preview.fused.mtp import plan as P


class Blocks:
    """``model``: a DecodeModel. Built with tables=True: rows may share a conversation (``bind``). Built without:
    row r is slot r (the like-for-like time of a pass without the readers' frame tables)."""

    def __init__(self, model):
        self.model, self.st = model, model.st
        self.slots = list(range(model.rows))
        self.framed = bool(getattr(model, "tables", False))

    def bind(self, slots) -> None:
        """slots[r]: the store slot (a conversation: the frames ``model.identity_frames(slot)``) row r appends to and
        reads. Rows of a group get the same slot. In place: four L1 tensors."""
        model, n = self.model, self.model.rows
        assert len(slots) == n and all(0 <= s < n for s in slots), slots
        if not self.framed:
            assert list(slots) == list(range(n)), "without frame tables row r is on slot r"
            return
        ids = [model.identity_frames(s) for s in slots]
        if len(set(slots)) == n:
            model.set_tables(ids)  # (the model's own call: no two rows share a frame)
        else:
            latent = [v for row in ids for v in model.lat_store.table(row)]
            keys = [v for row in ids for v in model.key_store.table(row)]
            st = self.st
            assert [t is u for t, u in zip(model.table_tensors(), self._tensors())] == [True] * 4
            st.a.sm.frame_tables.write(latent)  # sparse_mla's row reader
            st.a.frames.write(latent)  # the latent append (both program sets: one tensor)
            st.af.key_frames.write(keys)  # the key append of the full layers
            st.scan.frame_tables.write(keys)  # the scan's key reader
            ttnn.synchronize_device(model.mesh)
            model._bound = ids  # (what the model's own position check reads: the frames a row's table maps)
        self.slots = list(slots)

    def _tensors(self):
        st = self.st
        return [st.a.sm.frame_tables.tensor, st.a.frames.tensor, st.af.key_frames.tensor, st.scan.frame_tables.tensor]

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
                if self.framed:
                    model.bind_row(r, row.position)
                else:
                    model._next[r] = row.position  # (a model without tables: reset_row / its own steps only)
        if probe is not None:
            ids = model.step_probed(tokens, positions, after=probe)
            return (ids, model.read_logits()) if want_logits else ids
        return model.step(tokens, positions, want_logits=want_logits)
