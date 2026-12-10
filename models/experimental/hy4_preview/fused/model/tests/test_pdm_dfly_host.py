# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of PrefillDecodeModel in the DFly2 form (model/prefill_decode_model.py; spec
hy4_specs/dfly2_device_spec.md 4.3 and the WP1 review's F1.1), with a stand-in decode model: no mesh, no device.

* decode(): a plain pass of a model with verify blocks resets the device's advance to 1 a row, in the DFly2 form as
  in the MTP draft form (F1.1: only the MTP form did; behind a verify block the rows would advance by its width).
* The latent norms' eps: the decode side's must be the prefill stack's (4.3); the stack's is the checkpoint's (its
  config's, derived from config.json: 1e-6 on the preview, 1e-5 on tencent/Hy4; the constant 1e-6 without a
  checkpoint), so the other checkpoint's value is refused at the start.

Run with the mock cluster variable set (the rule of spec section 6: every pytest of this work), though nothing here
opens a device.
"""

import pytest

from models.experimental.hy4_preview.fused.model import prefill_decode_model as PDM


class StandIn:
    """The decode model's calls that PrefillDecodeModel.decode makes."""

    def __init__(self):
        self.advance, self.bound, self.steps = [], [], []

    def set_advance(self, advance=None):
        self.advance.append(advance)

    def rewrite_tables(self):
        return 0.0

    def next_position(self, row):
        return 0

    def bind_row(self, row, position):
        self.bound.append((row, position))

    def step(self, tokens, positions, want_logits=False):
        self.steps.append((list(tokens), list(positions)))
        return [7] * len(tokens)


def stand_in_model(dfly: bool, draft_steps=None):
    model = PDM.PrefillDecodeModel.__new__(PDM.PrefillDecodeModel)
    model.pooled, model.dfly, model.draft_steps = True, dfly, draft_steps
    model._tables_stale, model.table_s, model.table_writes = False, 0.0, 0
    model.dm = StandIn()
    return model


@pytest.mark.parametrize("form", ["dfly", "mtp", "plain"])
def test_decode_resets_the_advance(form):
    model = stand_in_model(dfly=form == "dfly", draft_steps=1 if form == "mtp" else None)
    ids = model.decode([(0, 11, 5), (3, 12, 9)])
    assert ids == [7, 7] and model.dm.bound == [(0, 5), (3, 9)]
    # (the plain form has no verify block: nothing to reset; the two forms with blocks reset it to 1 a row)
    assert model.dm.advance == ([] if form == "plain" else [None]), (form, model.dm.advance)


def test_latent_eps_must_be_the_stacks():
    from models.experimental.hy4_preview.checkpoint import checkpoint_or_none

    ck = checkpoint_or_none()
    own = 1e-6 if ck is None else ck.latent_eps  # (no checkpoint: the stack's constant)
    assert PDM.prefill_latent_eps() == own
    if ck is None:
        pytest.skip("HY4_HF_MODEL is not set: no PrefillDecodeModel without a checkpoint")
    other = 1e-5 if own == 1e-6 else 1e-6
    with pytest.raises(AssertionError, match="spec 4.3"):  # allow-pytest.raises: the constructor's own check
        # (refused before anything touches the mesh: the check comes before any allocation)
        PDM.PrefillDecodeModel(None, pool_frames=16, dfly=True, latent_eps=other)
