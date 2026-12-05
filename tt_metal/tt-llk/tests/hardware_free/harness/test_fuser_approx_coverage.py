# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A Quasar fused yaml cannot lose an approximate variant silently: the sweep may drop approx=True only for listed ops."""

from __future__ import annotations

import importlib
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import yaml

PYTHON_TESTS = Path(__file__).resolve().parents[2] / "python_tests"
sys.path.insert(0, str(PYTHON_TESTS))

from fuser import sweep  # noqa: E402
from helpers.chip_architecture import ChipArchitecture  # noqa: E402

QUASAR_YAMLS = sorted((PYTHON_TESTS / "fuser" / "tests" / "quasar").glob("*.yaml"))

# Approximate ELFs identical to the exact ones once loaded (their kernels never read APPROXIMATION_MODE).
DROPPED_DUPLICATES = {
    "Abs",
    "Digamma",
    "EqualZero",
    "GreaterThanEqualZero",
    "GreaterThanZero",
    "I0",
    "LessThanEqualZero",
    "LessThanZero",
    "Lgamma",
    "NotEqualZero",
    "Relu",
    "Sigmoid",
    "Silu",
    "Sqrt",
    "Square",
    "Tanh",
}


def test_only_listed_approximate_variants_are_dropped(monkeypatch):
    parser = importlib.import_module("fuser.quasar.parser")
    dropped = defaultdict(set)
    current = {}

    def reads(node):
        kept = parser.sfpu_reads_approximation_mode(node)
        if not kept:
            dropped[node["operation"]].add(current["yaml"])
        return kept

    quasar = SimpleNamespace(**{**vars(parser), "sfpu_reads_approximation_mode": reads})
    monkeypatch.setattr(sweep, "_get_parser", lambda: quasar)
    monkeypatch.setattr(sweep, "get_chip_architecture", lambda: ChipArchitecture.QUASAR)
    for path in QUASAR_YAMLS:
        current["yaml"] = path.name
        definition = yaml.load(path.read_text(), Loader=yaml.SafeLoader)
        for _ in sweep.expand_fuser_configs(f"quasar/{path.stem}", definition):
            pass

    assert (
        dropped
    ), "the sweep no longer drops any approximate variant; update DROPPED_DUPLICATES"
    unexpected = {
        op: sorted(files)
        for op, files in dropped.items()
        if op not in DROPPED_DUPLICATES
    }
    assert not unexpected, (
        f"approx=True variants dropped for ops not in DROPPED_DUPLICATES: {unexpected}. "
        "Add the op to _APPROX_MATHOPS if its kernel reads APPROXIMATION_MODE."
    )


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


def test_an_approximate_case_builds_the_approximate_kernel(monkeypatch):
    """A fixed approximation_mode: true is never swept or dropped, so an unlisted op would build the exact kernel."""
    parser = _use_quasar_parser(monkeypatch)
    exact = defaultdict(set)
    for path in QUASAR_YAMLS:
        definition = yaml.load(path.read_text(), Loader=yaml.SafeLoader)
        for _, config in sweep.expand_fuser_configs(f"quasar/{path.stem}", definition):
            for node in _sfpu_nodes(config):
                if (
                    node.get("approximation_mode") is True
                    and node["operation"] not in DROPPED_DUPLICATES
                    and not parser.sfpu_reads_approximation_mode(node)
                ):
                    exact[node["operation"]].add(path.name)
    unexpected = {op: sorted(files) for op, files in exact.items()}
    assert not unexpected, (
        f"approx=True cases build the exact kernel for ops not in DROPPED_DUPLICATES: {unexpected}. "
        "Add the op to _APPROX_MATHOPS if its kernel reads APPROXIMATION_MODE."
    )


def test_a_lone_approximate_choice_is_kept(monkeypatch):
    """approximation_mode: [true] has no exact choice to repeat, so its case stays."""
    _use_quasar_parser(monkeypatch)

    def modes(choices):
        node = {"type": "UnarySfpu", "operation": "Abs", "approximation_mode": choices}
        definition = {"operations": [{"math": [node]}]}
        return [
            sfpu["approximation_mode"]
            for _, config in sweep.expand_fuser_configs("quasar/abs", definition)
            for sfpu in _sfpu_nodes(config)
        ]

    assert modes([True]) == [True]
    assert modes([False, True]) == [False]
