# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3 — perf cells + guard set, selected from the golden LOOSE_CASES by case id.

Run under `scripts/run_safe_pytest.sh --profile` to read DEVICE KERNEL DURATION per case; a plain run is a
correctness gate (the golden runner's own tolerances).
"""

import os

import pytest
import torch

from eval.golden_tests.gen_avg_pool2d.feature_spec import LOOSE_CASES
from eval.golden_tests.gen_avg_pool2d.helpers import run_gen_avg_pool2d

_BY_ID = {c["extras"]["case_id"].split("-")[-1]: c for c in LOOSE_CASES}
# perf targets (002, 005) + one guard per kernel path x layout x placement
CASE_IDS = ["013", "002", "005", "009", "001", "010", "020", "017", "008", "018", "019", "004", "007", "021"]
# GAP_PERF_IDS="002,005" narrows the set (the --profile wrapper does not forward -k / node ids reliably)
if os.environ.get("GAP_PERF_IDS"):
    CASE_IDS = [c for c in os.environ["GAP_PERF_IDS"].split(",") if c in _BY_ID]


# GAP_KNOBS="R2_SPLIT_CT=4,R2_SPLIT_CHUNKS=2" overrides program-descriptor module knobs (measurement sweeps)
_KNOBS = [kv.split("=") for kv in os.environ.get("GAP_KNOBS", "").split(",") if "=" in kv]


@pytest.mark.parametrize("cid", CASE_IDS)
def test_perf_case(device, cid, monkeypatch):
    import ttnn.operations.gen_avg_pool2d.gen_avg_pool2d_program_descriptor as pd

    for k, v in _KNOBS:
        cur = getattr(pd, k)
        if v == "None":
            val = None
        elif isinstance(cur, bool):
            val = v not in ("0", "False")
        else:
            val = type(cur or 0)(v)
        monkeypatch.setattr(pd, k, val)
    torch.manual_seed(0)
    case = dict(_BY_ID[cid])
    run_gen_avg_pool2d(case.pop("inputs"), device=device, **case)
