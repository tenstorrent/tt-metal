# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of PrefillDecodeModel in the DFly2 form (model/prefill_decode_model.py; spec
hy4_specs/dfly2_device_spec.md 4.3 and the WP1 review's F1.1), with a stand-in decode model: no mesh, no device.

* decode(): a plain pass of a model with verify blocks resets the device's advance to 1 a row, in the DFly2 form as
  in the MTP draft form (F1.1: only the MTP form did; behind a verify block the rows would advance by its width).
* The latent norms' eps: the decode side's must be the prefill stack's (4.3); the stack's is its config's
  (Hy4Config.LOW_RANK_NORM_EPS, 1e-6 today), so latent_eps=1e-5 is refused at the start and 1e-6 / None pass.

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
    assert PDM.prefill_latent_eps() == 1e-6  # (Hy4Config.LOW_RANK_NORM_EPS today: the preview's; #68938 moves it)
    with pytest.raises(AssertionError, match="spec 4.3"):  # allow-pytest.raises: the constructor's own check
        # (refused before anything touches the mesh: the check comes before any allocation)
        PDM.PrefillDecodeModel(None, pool_frames=16, dfly=True, latent_eps=1e-5)
