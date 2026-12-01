# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-seed, stratified sample of test_golden.py's cases.

The full golden grid (~116k cases, ~9.5k of them run) takes too long on one card for a gate that reruns after every
change. This file runs a reproducible sample of the cases that run (skipped cells are left out):

- every xfail cell (unsupported, must raise NotImplementedError),
- every block-sharded COL_MAJOR cell, and a quota of height-sharded, block-sharded, L1-interleaved and DRAM cells,
  each stratum filled first with cases that add an unseen axis value, then at random (seed 0),
- every test_op_loose case (including the large-mean set).
"""

from __future__ import annotations

import random

import pytest

from eval.golden_harness import parametrize_cases, parametrize_loose_cases
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import (
    INPUTS,
    INVALID,
    LOOSE_CASES,
    TARGET,
)
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import run_groupnorm_sc_N_1_HW_C
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.test_golden import _with_case_tag, shape_id
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import (  # type: ignore
    EXCLUSIONS,
    INPUT_TAGGERS,
    SUPPORTED,
)

pytestmark = pytest.mark.use_module_device

SEED = 0
# Cases per placement stratum; a stratum smaller than its quota is taken whole.
QUOTAS = {"COL": 36, "HS": 40, "BS": 40, "L1": 50, "DRAM": 134}


def _kind(inputs) -> str:
    if len(inputs) == 2 or inputs[2] is None:
        return "DRAM"
    if inputs[2] == "L1":
        return "L1"
    return inputs[3] if len(inputs) > 3 and inputs[3] in ("HS", "COL") else "BS"


def _mark_names(param) -> set:
    return {m.name for m in param.marks}


def _pick(params, quota, rng):
    """Greedy axis-value coverage first, then a random fill, both in a seeded order."""
    order = list(params)
    rng.shuffle(order)
    if len(order) <= quota:
        return order
    seen, chosen, rest = set(), [], []
    for p in order:
        new = {(k, str(v)) for k, v in p.values[1].items()} - seen
        if new and len(chosen) < quota:
            chosen.append(p)
            seen |= new
        else:
            rest.append(p)
    return chosen + rest[: quota - len(chosen)]


def _sample():
    rng = random.Random(SEED)
    all_cases = parametrize_cases(TARGET, INPUTS, INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, INVALID, shape_id=shape_id)
    xfail = [p for p in all_cases if "xfail" in _mark_names(p)]
    runs = [p for p in all_cases if not _mark_names(p) & {"skip", "xfail"}]
    picked = list(xfail)
    for kind, quota in QUOTAS.items():
        picked += _pick([p for p in runs if _kind(p.values[0]) == kind], quota, rng)
    index = {id(p): i for i, p in enumerate(all_cases)}
    return sorted(picked, key=lambda p: index[id(p)])


@pytest.mark.parametrize("inputs,axes", _sample())
def test_op(inputs, axes, device):
    run_groupnorm_sc_N_1_HW_C(inputs, device=device, **axes)


@pytest.mark.parametrize(
    "inputs,axes,extras",
    _with_case_tag(
        parametrize_loose_cases(LOOSE_CASES, INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, INVALID, shape_id=shape_id)
    ),
)
def test_op_loose(inputs, axes, extras, device):
    run_groupnorm_sc_N_1_HW_C(inputs, device=device, extras=extras, **axes)
