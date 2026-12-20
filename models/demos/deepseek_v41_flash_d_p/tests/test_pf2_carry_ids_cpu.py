# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): DSV41_PF2_CARRY_IDS=1 (the carry id tables as tensor ops) gives the loops' tables bit for bit, over random owners,
starts and lo, for attention.ring_carry_ids and store_api.ring_select_ids; the asserts still fire on a bad owner."""

import importlib.abc
import importlib.machinery
import sys
import types
from unittest import mock

import torch


class _Fake(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """ttnn.bringup is the image's fork (compiled ops): a mock module where the host's ttnn has none (the id math needs none of it)"""

    def find_spec(self, name, path, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.startswith("ttnn.bringup") else None

    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name)
        m.__path__ = []
        m.__spec__ = spec
        return m

    def exec_module(self, module):
        pass


try:
    import ttnn.bringup  # noqa: F401
except ImportError:
    sys.meta_path.insert(0, _Fake())

from models.demos.deepseek_v41_flash_d_p.tt import attention as A
from models.demos.deepseek_v41_flash_d_p.tt import store_api as SA


def _ring(g, chips):
    nb = A.RING // 32
    own = [
        None if int(torch.randint(0, 3, (1,), generator=g)) == 0 else int(torch.randint(0, chips, (1,), generator=g))
        for _ in range(nb)
    ]
    r = types.SimpleNamespace(own=own, BLOCKS=nb, pos=[0] * nb, vend=[0] * nb)
    r.holds = lambda a, b: True
    return r


def test_carry_ids_vectorised_equal_loops(monkeypatch):
    g = torch.Generator().manual_seed(1)
    chips = 32
    for _ in range(600):
        ring = _ring(g, chips)
        start = int(torch.randint(0, 40000, (1,), generator=g)) * int(torch.randint(1, 3, (1,), generator=g)) // 1
        if _ % 7 == 0:
            start = int(torch.randint(0, 300, (1,), generator=g))
        lo = (
            int(torch.randint(0, 3, (1,), generator=g))
            * int(torch.randint(0, max(1, start + 1), (1,), generator=g))
            // 2
        )
        monkeypatch.setenv("DSV41_PF2_CARRY_IDS", "0")
        a = A.ring_carry_ids(ring, start, lo, chips)
        s_a = SA.ring_select_ids(ring, start, chips)
        monkeypatch.setenv("DSV41_PF2_CARRY_IDS", "1")
        b = A.ring_carry_ids(ring, start, lo, chips)
        s_b = SA.ring_select_ids(ring, start, chips)
        assert a.dtype == b.dtype == torch.long and torch.equal(a, b), (start, lo, ring.own)
        assert s_a.dtype == s_b.dtype == torch.long and torch.equal(s_a, s_b), (start, ring.own)


def test_bad_owner_still_asserts(monkeypatch):
    monkeypatch.setenv("DSV41_PF2_CARRY_IDS", "1")
    ring = types.SimpleNamespace(own=[99] * 6, BLOCKS=6, pos=[0] * 6, vend=[0] * 6, holds=lambda a, b: True)
    try:
        A.ring_carry_ids(ring, 1000, 0, 32)
    except AssertionError:
        return
    raise RuntimeError("a bad owner was not refused")


def test_live_dir_wins_over_the_environment(monkeypatch, tmp_path):
    from models.demos.deepseek_v41_flash_d_p.tt import pf2_flags

    monkeypatch.delenv("DSV41_PF2_LIVE_DIR", raising=False)
    monkeypatch.setenv("DSV41_PF2_X", "0")
    assert not pf2_flags.on("DSV41_PF2_X")
    monkeypatch.setenv("DSV41_PF2_X", "1")
    assert pf2_flags.on("DSV41_PF2_X")
    monkeypatch.setenv("DSV41_PF2_LIVE_DIR", str(tmp_path))
    assert pf2_flags.on("DSV41_PF2_X")  # (no file: the environment)
    (tmp_path / "DSV41_PF2_X").write_text("0")
    assert not pf2_flags.on("DSV41_PF2_X")
    (tmp_path / "DSV41_PF2_X").write_text("1")
    assert pf2_flags.on("DSV41_PF2_X")
