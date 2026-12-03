# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""G0 (CPU, no ttnn) of tt/indirect.py (pone perf-trace Blocker 1): the Ind value type, its word spec (the fork's
prepared_program.indirect(word, shift) packing), the host model of the kernel's arithmetic, const / split, the table
registry. Run with ttnn imports blocked (a scratch copy; the module imports no ttnn at load)."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "pone_indirect", Path(__file__).resolve().parents[1] / "tt" / "indirect.py"
)
I = importlib.util.module_from_spec(_spec)
sys.modules["pone_indirect"] = I  # (dataclasses resolves the module of the class)
_spec.loader.exec_module(I)


def test_spec_packing_matches_the_fork():
    assert I.Ind(0).spec == 0
    assert I.Ind(63).spec == 63
    assert I.Ind(5, shift=2).spec == 5 | (2 << 16)
    assert I.Ind(7, 31).spec == 7 | (31 << 16)


@pytest.mark.parametrize(
    "args",
    [dict(word=64), dict(word=-1), dict(word=0, shift=32), dict(word=0, mul=1 << 32), dict(word=0, add=-1)],
)
def test_ind_refuses(args):
    try:
        I.Ind(**args)
    except ValueError:
        return
    raise AssertionError(f"Ind({args}) accepted")


def test_value_is_the_kernels_uint32_arithmetic():
    words = list(range(1000, 1064))
    words[3] = 0xFFFFFFFF
    assert I.Ind(5).value(words) == 1005
    assert I.Ind(5, shift=2).value(words) == 1005 >> 2
    assert I.Ind(5, 0, 3, 11).value(words) == 1005 * 3 + 11
    assert I.Ind(3, 0, 2, 5).value(words) == (0xFFFFFFFF * 2 + 5) & 0xFFFFFFFF  # wraps like the RISC
    # RoPE rows: s0 = (start >> 5) * wt as one Ind on the start word
    start, wt = 13 * 32 + 7, 4
    w = [0] * 64
    w[0] = start
    assert I.Ind(0, shift=5, mul=wt).value(w) == (start >> 5) * wt


def test_const_split_any_ind():
    c = I.const(1234)
    assert c.value([99] * 64) == 1234 and c.spec == 0 and (c.mul, c.add) == (0, 1234)
    specs, affine = I.split([I.Ind(2, 1, 3, 4), 7, I.Ind(9)])
    assert specs == [2 | (1 << 16), 0, 9]
    assert affine == [(3, 4), (0, 7), (1, 0)]
    assert I.any_ind([1, 2, I.Ind(0)]) and not I.any_ind([1, 2, 3])


def test_table_registry():
    class Mesh:
        pass

    m1, m2 = Mesh(), Mesh()
    t1 = object()
    I.set_table(m1, t1)
    assert I.table(m1) is t1
    try:
        I.table(m2)
    except RuntimeError as e:
        assert "set_table" in str(e)
    else:
        raise AssertionError("table() of an unregistered mesh")


def test_switch(monkeypatch):
    for k in ("PONE_P_INDIRECT", "PONE_P_TRACE"):
        monkeypatch.delenv(k, raising=False)
    assert not I.on()
    monkeypatch.setenv("PONE_P_INDIRECT", "1")
    assert I.on()
    monkeypatch.delenv("PONE_P_INDIRECT")
    monkeypatch.setenv("PONE_P_TRACE", "1")
    assert I.on()
    assert os.environ.get("PONE_P_INDIRECT") is None
