# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: tokens_equal (the traced-vs-eager acceptance of the GSM8K harness) on synthetic dumps."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf" / "prefill"))
import tokens_equal as te  # noqa: E402


def dump(d, label, b, tokens, qidx=(0, 1)):
    torch.save(
        dict(tokens=tokens, plen=torch.tensor([3, 3]), qidx=list(qidx), p=2, first=[1, 2]), d / f"{label}_b{b}.pt"
    )


def test_identical_and_first_difference(tmp_path):
    t = torch.arange(12).reshape(2, 6)
    dump(tmp_path, "a", 0, t)
    dump(tmp_path, "b", 0, t.clone())
    assert te.compare("a", "b", tmp_path)["identical"] == 1
    u = t.clone()
    u[1, 4] += 1
    dump(tmp_path, "c", 0, u)
    r = te.compare("c", "b", tmp_path)
    assert r["identical"] == 0 and r["batches"][0]["first_diff"] == {1: 4} and r["batches"][0]["lanes_identical"] == 1
    assert te.main(["--own", "c", "--base", "b", "--dir", str(tmp_path)]) == 1
    assert te.main(["--own", "a", "--base", "b", "--dir", str(tmp_path)]) == 0


def test_other_composition_or_nothing_to_compare_fails(tmp_path):
    t = torch.arange(12).reshape(2, 6)
    dump(tmp_path, "a", 0, t)
    dump(tmp_path, "b", 0, t.clone(), qidx=(0, 2))
    assert te.compare("a", "b", tmp_path)["batches"][0]["identical"] is False
    assert te.main(["--own", "a", "--base", "zzz", "--dir", str(tmp_path)]) == 1  # no common batch
