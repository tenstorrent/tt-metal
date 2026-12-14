# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A Quasar fused yaml keeps every approximate variant it sweeps: no approx=True id is dropped."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PYTHON_TESTS = Path(__file__).resolve().parents[2] / "python_tests"
sys.path.insert(0, str(PYTHON_TESTS))

from fuser import sweep  # noqa: E402
from helpers.chip_architecture import ChipArchitecture  # noqa: E402


def _use_quasar_parser(monkeypatch):
    parser = importlib.import_module("fuser.quasar.parser")
    monkeypatch.setattr(sweep, "_get_parser", lambda: parser)
    monkeypatch.setattr(sweep, "get_chip_architecture", lambda: ChipArchitecture.QUASAR)
    return parser


def _sfpu_nodes(config):
    for stage in config.get("operations", []):
        for section in ("math", "pack"):
            for node in stage.get(section, []):
                if node.get("type") in ("UnarySfpu", "BinarySfpu", "TernarySfpu"):
                    yield node


def _swept_modes(monkeypatch, operation, choices):
    _use_quasar_parser(monkeypatch)
    node = {"type": "UnarySfpu", "operation": operation, "approximation_mode": choices}
    definition = {"operations": [{"math": [node]}]}
    return [
        (name, sfpu["approximation_mode"])
        for name, config in sweep.expand_fuser_configs("quasar/op", definition)
        for sfpu in _sfpu_nodes(config)
    ]


def test_both_approximation_modes_are_swept_for_every_op(monkeypatch):
    """Both modes are swept whether or not the op's kernel reads APPROX; each keeps its own id."""
    for operation in ("Abs", "I0", "Digamma", "Exp"):
        swept = _swept_modes(monkeypatch, operation, [False, True])
        assert [mode for _, mode in swept] == [False, True], operation
        assert len({name for name, _ in swept}) == 2, operation
        assert swept[1][0].endswith("approximation_mode_True"), operation


def test_a_lone_approximate_choice_is_kept(monkeypatch):
    """approximation_mode: [true] is a single choice, so its case stays."""
    assert [mode for _, mode in _swept_modes(monkeypatch, "Abs", [True])] == [True]
