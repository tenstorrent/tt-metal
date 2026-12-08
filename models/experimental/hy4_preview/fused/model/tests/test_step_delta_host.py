# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the M-RoPE delta words of the step page (model/ends_fused.py StepInputs(delta=True),
kernels/step_in.cpp HY4_STEP_DELTA; spec hy4_specs/dfly2_device_spec.md 2.3, the WP1 review's F1.5): no mesh, no
device (a StepInputs without its tensors: only the host's arithmetic of the page and of ``expected``).

* The page: the 8 deltas in words W_DELTA .. W_DELTA + 7 as int32 (a negative delta two's complement), every other
  word as without deltas; ``_page_now`` (the pack's copy) the same; the kernel's constant W_DELTA is the module's.
* expected(): positions, contexts (the store's addresses, the scan) are the token index's, as with no delta; the RoPE
  row tiles and cos / sin are the table's at index + delta, clamped at 0 and at the table's end (the kernel's
  clamp).
"""

from pathlib import Path

import torch

from models.experimental.hy4_preview.fused.model import ends_fused as EF

TABLE = 4096


def inputs(deltas):
    s = EF.StepInputs.__new__(EF.StepInputs)
    s.rows, s.users, s.table_positions = EF.ROWS, EF.ROWS, TABLE
    s.steps, s.passes = [1] * EF.ROWS, 0
    s.deltas = None if deltas is None else list(deltas)
    return s


DELTAS = [0, -3, 5, -(1 << 20), 0, 7, -1, 2]
POSITIONS = [10, 2, 100, 50, None, TABLE - 3, 0, 999]


def test_page_words_carry_the_deltas():
    plain, mrope = inputs(None), inputs(DELTAS)
    a, b = plain.page_words(POSITIONS), mrope.page_words(POSITIONS)
    want = torch.tensor([d & 0xFFFFFFFF for d in DELTAS], dtype=torch.int64)
    assert torch.equal(b[EF.W_DELTA : EF.W_DELTA + 8], want)
    rest = torch.ones(EF.PAGE_WORDS, dtype=torch.bool)
    rest[EF.W_DELTA : EF.W_DELTA + 8] = False
    assert torch.equal(a[rest], b[rest]) and not a[EF.W_DELTA : EF.W_DELTA + 8].any()
    mrope.held = [EF.IDLE if p is None else p for p in POSITIONS]
    assert mrope._page_now() == b.tolist()
    # the kernel's word is the module's
    text = (Path(EF.__file__).parent / "kernels" / "step_in.cpp").read_text()
    assert f"constexpr uint32_t W_DELTA = {EF.W_DELTA};" in text
    assert EF.W_DELTA + 8 <= EF.PAGE_WORDS and EF.W_DELTA >= EF.W_PASSES + 1


def test_expected_moves_only_the_rope():
    plain, mrope = inputs(None), inputs(DELTAS)
    a, b = plain.expected(POSITIONS), mrope.expected(POSITIONS)
    assert torch.equal(a["positions"][:8], b["positions"][:8]) and torch.equal(a["contexts"], b["contexts"])
    # the RoPE of every row is the plain model's at index + delta, clamped as the kernel clamps
    shifted = [None if p is None else min(max(0, p + d), TABLE - 1) for p, d in zip(POSITIONS, DELTAS)]
    c = plain.expected([0 if p is None else p for p in shifted])
    for key in ("rope", "cs"):
        assert torch.equal(b[key], c[key]), key
    # rows with a delta that moves the angle differ from the plain model's; rows with 0 (or clamped to the same) not
    cs_a, cs_b = a["cs"].reshape(8, -1), b["cs"].reshape(8, -1)
    for r, (p, d) in enumerate(zip(POSITIONS, DELTAS)):
        same = p is None or shifted[r] == p
        assert torch.equal(cs_a[r], cs_b[r]) == same, (r, p, d)
