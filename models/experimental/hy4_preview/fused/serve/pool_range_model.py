# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``PrefillDecodeModel`` with the draft form on the base model's RANGE form, for the vLLM classes beside this file.

``fused/model/decode_model.py`` ``DecodeModel(mtp=True)`` with ``set_draft_input(block, steps)`` is the draft form the
device runs today: the MTP layer's P2 takes each row's selection as the range [max(start, top + 1 - topk), top] (no
selection table, nothing for the host to write a pass but the starts page when a row is bound to another request),
the fill and the draft steps run on EVERY live row of EVERY pass (the chain "rows": whichever row turns out to be its
block's anchor has the drafts behind it), and the layer's experts in the shared order are the model's own business.

``fused/model/prefill_decode_model.py`` as the trunk has it still builds the form before (``PoolDraftModel``: a fill
table the host writes before a pass whose draft rows changed, the chain of a block's last row only). The serving
loop's branch replaced it in that file (hy4-kernel/g50-engine 3b036fd3c2e); this module gives the vLLM classes the
same model WITHOUT that file changing here:

    RangePoolModel    PrefillDecodeModel whose decode model is DecodeModel(mtp=True) (when draft_steps is given) and
                      whose ``decode_blocks`` hands each block's start to ``DecodeModel.set_draft_starts``.

Once prefill_decode_model.py has no ``PoolDraftModel`` (that branch merged), ``RangePoolModel`` IS
``PrefillDecodeModel`` and this module is a name.
"""

from __future__ import annotations

from models.experimental.hy4_preview.fused.model import prefill_decode_model as PDM
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

if not hasattr(PDM, "PoolDraftModel"):  # (the pool model is in the range form itself)
    RangePoolModel = PDM.PrefillDecodeModel
else:

    class RangeDraftModel(DecodeModel):
        """DecodeModel(mtp=True), constructed the way ``PrefillDecodeModel.__init__`` constructs its draft model."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, mtp=True, **kwargs)

        def set_fill_rows(self, rows: dict) -> float:
            """What ``PrefillDecodeModel.decode`` still says before a plain pass (the fill's table of the form
            before). The range form has no table: every live row's fill reads its range."""
            return 0.0

    class RangePoolModel(PDM.PrefillDecodeModel):
        def __init__(self, *args, **kwargs):
            named = PDM.PoolDraftModel  # (the name __init__ builds the draft form's decode model by)
            PDM.PoolDraftModel = RangeDraftModel
            try:
                super().__init__(*args, **kwargs)
            finally:
                PDM.PoolDraftModel = named

        def decode_blocks(self, blocks) -> list:
            """One decode pass of verify blocks (fused/serve/engine.py Block): DecodeModel.decode_blocks on the pool.
            Every row of a block is bound to the block's conversation (set_tables with the same frames). The MTP
            layer has entries from the request's first decode position on (``Block.start``): the fill's and the
            steps' range starts there; the chips' page is written when a value changed. Returns
            [(accepted, tokens, drafts)] in order."""
            assert self.pooled and self.draft_steps is not None, "PrefillDecodeModel(pool_frames=, draft_steps=)"
            if self._tables_stale:
                self.table_s += self.dm.rewrite_tables()
                self.table_writes += 1
                self._tables_stale = False
            dm = self.dm
            starts = list(dm.draft_start)
            for b in blocks:
                for row in b.rows:
                    starts[row] = int(getattr(b, "start", 0))
            dm.set_draft_starts(starts)
            return dm.decode_blocks(blocks)
