# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Which chunk size prefill chooses, on the host alone: `take` and its constants are read out of prefill.py, whose import would open the boards.
Every prompt ends where it should, and no chunk's size reaches past position 1,048,576, where Dsa.inputs would end the server."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

BLOCK, REACH = 256, 1 << 20
SIZES = [(128, 512, 2048), (128, 512), (128,)]


def load():
    tree = ast.parse((Path(__file__).parents[1] / "tt/prefill/prefill.py").read_text())
    const = [n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id in ("BLOCK", "REACH", "MS")]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Prefill")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "take")
    space = {}
    exec(compile(ast.Module([*const, fn], []), "take", "exec"), space)
    return space["take"]


def walk(take, sizes, at, last, **start):
    """the loop of Backend.prefill -> [(start, tokens, size)] of the chunks"""
    out, me = [], SimpleNamespace(sizes=sizes)
    while at < last:
        if at % BLOCK == 0:
            n = take(me, last - at, **({"start": at} if start.get("tell") else {}))
            assert 0 < n <= last - at or n == sizes[0] > last - at
            out.append((at, n, next(T for T in sizes if n <= T)))
        else:
            n = 1
        at += n
    return out


@pytest.mark.parametrize("sizes", SIZES)
def test_no_chunk_reaches_past_the_end(sizes):
    take = load()
    for at in range(REACH - 4096, REACH, BLOCK):
        for last in (*range(at + 1, REACH, 7), REACH - 1):
            for start, n, T in walk(take, sizes, at, last, tell=True):
                assert start + T <= REACH, (at, last, start, n, T)


def test_the_check_sees_the_fault():
    """without the start, as before, some chunks do reach past the end"""
    take, at = load(), REACH - 1792
    assert any(start + T > REACH for start, _, T in walk(take, SIZES[0], at, REACH - 1))


@pytest.mark.parametrize("sizes", SIZES)
def test_elsewhere_the_choice_is_the_old_one(sizes):
    take, me = load(), SimpleNamespace(sizes=sizes)
    assert all(take(me, left, at) == take(me, left) for left in range(1, 6000, 13) for at in (0, 256, 130816, REACH - 8192))
