# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (dnij_t0_common installs the CPU stub before the code under test is imported)
"""DS41F-0178 (12-06) T0, CPU only: ``V41_EXPORT_ZERO_SLOT=range`` (one page-range DRAMZeroFill a tensor) leaves a
two-user export exactly as the per-batch ``loop`` does -- only the slot's batches zero, the other user's untouched --
for ``zero_slot`` and ``zero_windows``. The device half (the range kernel on real shapes): dnij_zero_slot_device.py.

Run (no conftest: the tree's root conftest imports the real ttnn):
    cd models/demos/deepseek_v3_d_p/tests/v41_dnij
    python -m pytest -p no:cacheprovider -p no:benchmark --noconftest -c /dev/null --rootdir . test_dnij_zero_slot_t0.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dnij_t0_common import export_for, plain  # noqa: E402,F401  (installs the stub first)

import pytest  # noqa: E402
import torch  # noqa: E402

from models.demos.deepseek_v3_d_p.tt.v41 import kv_export  # noqa: E402

S = 10240


def _filled(users):
    exp = export_for(S, users=users, decoder=False)
    for t in exp.tensors().values():
        n = t.t.numel()
        t.t.copy_((torch.arange(n) % 200 + 1).reshape(t.t.shape).to(t.t.dtype))
    return exp


def _after(mode, monkeypatch, op, slot, users=2):
    monkeypatch.setenv("V41_EXPORT_ZERO_SLOT", mode)
    exp = _filled(users)
    getattr(exp, op)(slot)
    return {k: t.t.clone() for k, t in exp.tensors().items()}


@pytest.mark.parametrize("op", ["zero_slot", "zero_windows"])
@pytest.mark.parametrize("slot", [0, 1])
def test_range_equals_loop(plain, monkeypatch, op, slot):
    loop, rng = _after("loop", monkeypatch, op, slot), _after("range", monkeypatch, op, slot)
    touched = {"zero_slot": {"swa", "win", "ent2", "ent1", "idx2", "idx1"}, "zero_windows": {"swa", "win"}}[op]
    for k in loop:
        assert torch.equal(loop[k], rng[k]), k
        b = loop[k].shape[0]
        if k == "zero":
            assert float(rng[k].abs().min()) > 0, k  # the shared zero source: never touched by one user's zeroing
            continue
        per = b // 2
        mine, other = rng[k][slot * per : (slot + 1) * per], rng[k][(1 - slot) * per : (2 - slot) * per]
        assert float(other.abs().min()) > 0, k
        if k in touched:
            assert float(mine.abs().sum()) == 0, k
        else:
            assert float(mine.abs().min()) > 0, k


def test_single_user_takes_zero_all(plain, monkeypatch):
    for mode in ("loop", "range"):
        monkeypatch.setenv("V41_EXPORT_ZERO_SLOT", mode)
        exp = _filled(1)
        exp.zero_slot(0)
        assert all(float(t.t.abs().sum()) == 0 for t in exp.tensors().values())


def test_mode_refuses_unknown(monkeypatch):
    monkeypatch.setenv("V41_EXPORT_ZERO_SLOT", "fast")
    with pytest.raises(ValueError, match="expected range or loop"):  # allow-pytest.raises: --noconftest
        kv_export.zero_slot_mode()
    monkeypatch.delenv("V41_EXPORT_ZERO_SLOT")
    assert kv_export.zero_slot_mode() == "range"
