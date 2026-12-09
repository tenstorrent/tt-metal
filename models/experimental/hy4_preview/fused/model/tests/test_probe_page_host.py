# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A probe behind a DFly2 pass (DecodeModel.time_pass with the drafter on the device, R4; WP8 review), host only: no
ttnn, nothing on a device.

A probe replays the pass's traces (the section, S steps, the verify) behind the pass. The section drafts from the
drafter's state, which the pass's own keep has rewritten, so a replay's DRAFT page differs from the pass's; a DRAFT
row left a DRAFT row would feed that other draft and the verify would rewrite the KV row of its position (a committed
position when the pass accepted the row's draft) with another token's latent. walk.dfly_probe_page forces every live
row to the token it ran (the fed page of the pass's read).

  test_probe_replays_feed_what_the_pass_fed   every pass of the emulated loops of test_dfly_in_host.py (device passes,
        host-written passes with DRAFT rows, accepted blocks, prompt-forced blocks, fallbacks): the pass through forms
        3 and 4 with its draft page, then three replays of the probe page with OTHER draft pages and other HEAD ids:
        every replay feeds every row the token and the position the pass fed (so the verify writes every KV row, the
        kept rows and the snapshots with what they hold), with the pass's sources and starts (the section reads the
        same source rows); the forced page stays (sticky). The page as time_pass made it before (DRAFT rows left DRAFT
        rows) feeds other tokens on accepted rows of the same passes: the fault the review found.
  test_probe_page_refuses_a_fed_page_of_another_pass   a fed page whose positions or TOKEN rows are not the mirror's.

Lines start with HY4_DF8P.
"""

import random

import pytest

from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.tests import test_dfly_in_host as D

VOCAB = D.VOCAB


def _old_page(mirror, wiring, last):
    """The probe page as _walk_time_pass made it before the review: the mirror's kinds as they are."""
    tokens, pos, kinds, src = mirror
    live = [p < W.IDLE_FROM for p in pos]
    return W.dfly_host_page(
        tokens, [p if ok else None for p, ok in zip(pos, live)], kinds,
        [v if v != W.NONE else None for v in src], wiring, last, sticky=True,
    )  # fmt: skip


def test_probe_replays_feed_what_the_pass_fed():
    cases, _ = D.recorded()
    rng = random.Random(88)  # bearer:disable python_lang_weak_random
    checked = draft_passes = draft_rows = old_wrong = 0
    for page, ids, forced, source, drafts in cases:
        mirror = W.dfly_walk(page, ids, forced, source)
        _, fed3, src16, _, fed4, _ = D.split(page, ids, forced, source, drafts)
        bcast0 = W.dfly_in_walk(page, ids, forced, source, VOCAB, D.MASK)[0]
        tokens, positions, kinds, src = mirror
        live = [p < W.IDLE_FROM for p in positions]
        if not any(live):
            continue
        ppage, pforced, psource, _ = W.dfly_probe_page(mirror, fed4, page[16:24], page[24:32])
        assert pforced[W.STICKY] == 1
        n_draft = sum(k == W.KIND_DRAFT for k in kinds)
        draft_passes += n_draft > 0
        draft_rows += n_draft
        for _ in range(3):
            other = [rng.randrange(VOCAB) for _ in range(8)] + [0] * 8
            ids2 = [rng.randrange(VOCAB) for _ in range(8)] + [0] * 8
            bcast, f3, s16, clear, f4, behind = D.split(ppage, ids2, pforced, psource, other)
            assert not clear and behind == pforced, "a sticky page: every replay takes it again"
            for r in range(8):
                if live[r]:
                    assert (f4[r], f4[8 + r]) == (fed4[r], fed4[8 + r]), (r, f4, fed4)
                    assert s16[r] == src16[r] and bcast[24 + r] == bcast0[24 + r], (r, s16, src16)
                    assert bcast[r] == fed4[r], (r, bcast, fed4)  # (a TOKEN row: its token is its table id)
                else:
                    assert f4[8 + r] >= W.IDLE_FROM and f4[r] == 0, (r, f4)
            checked += 1
        if n_draft:  # (the page before the fix: a DRAFT row takes the replay's own draft)
            opage, oforced, osource, _ = _old_page(mirror, page[16:24], page[24:32])
            other = [(int(d) + 1) % VOCAB for d in drafts[:8]] + [0] * 8
            f4 = D.split(opage, ids, oforced, osource, other)[4]
            old_wrong += any(f4[r] != fed4[r] for r in range(8) if kinds[r] == W.KIND_DRAFT)
    assert checked > 300 and draft_passes > 20 and old_wrong == draft_passes, (checked, draft_passes, old_wrong)
    print(
        f"HY4_DF8P {checked} probe replays behind {checked // 3} passes ({draft_passes} with {draft_rows} DRAFT rows): "
        f"every row fed what the pass fed; the old page fed other drafts behind {old_wrong} of them"
    )


def test_probe_page_refuses_a_fed_page_of_another_pass():
    tokens = [5, 0, 0, 9, 0, 0, 0, 0]
    positions = [100, 101, 102, 300, W.IDLE, W.IDLE, W.IDLE, W.IDLE]
    kinds = [W.KIND_TOKEN, W.KIND_DRAFT, W.KIND_DRAFT, W.KIND_TOKEN] + [W.KIND_IDLE] * 4
    src = [0, 0, 0, W.NONE] + [W.NONE] * 4
    wiring = [W.wiring_word(0, j, 3) for j in range(3)] + [W.wiring_word(3, 0, 1)] + [0] * 4
    last = [W.IDLE_FROM - 1] * 8
    fed = [5, 77, 78, 9, 0, 0, 0, 0] + positions
    page, forced, source, mirror = W.dfly_probe_page((tokens, positions, kinds, src), fed, wiring, last)
    assert mirror[2] == [W.KIND_TOKEN] * 4 + [W.KIND_IDLE] * 4 and mirror[0][:4] == [5, 77, 78, 9]
    assert source[:4] == [0, 0, 0, W.NONE] and forced[1] == W.FORCED | 77
    with pytest.raises(AssertionError, match="position"):  # allow-pytest.raises: a host assertion, no device
        W.dfly_probe_page(
            (tokens, positions, kinds, src), [5, 77, 78, 9, 0, 0, 0, 0] + [100, 102] + positions[2:], wiring, last
        )
    with pytest.raises(AssertionError, match="fed"):  # allow-pytest.raises: a host assertion, no device
        W.dfly_probe_page((tokens, positions, kinds, src), [6, 77, 78, 9, 0, 0, 0, 0] + positions, wiring, last)
