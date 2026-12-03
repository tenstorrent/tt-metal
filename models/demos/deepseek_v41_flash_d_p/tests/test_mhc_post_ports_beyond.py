# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PM.1 (FFN_FEED_PORTS): the fork's mhc_post with the feed's port cores past the matmul cap (feed_ports_beyond)
against the ports inside it, on the model's mesh (resident runner, no model load):
ttnn/ttnn/bringup/ds41/mhc_post/tests/unit/test_mhc_post_ports_beyond.py's cases, smallest first. MHCPB_CASES (a
comma list of case ids) picks some."""

import importlib.util
import os
from pathlib import Path

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True


def _fork_test(name):
    path = Path(__file__).resolve().parents[4] / f"ttnn/ttnn/bringup/ds41/mhc_post/tests/unit/{name}.py"
    spec = importlib.util.spec_from_file_location(f"ds41_mhc_post_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("MHCPB_CASES",)


@mesh_parametrize(timeout_s=900)
def test_mhc_post_ports_beyond(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    _mod = _fork_test(
        "test_mhc_post_ports_beyond"
    )  # (by path: importing ttnn.bringup.ds41.mhc_post.tests would shadow the op)
    CASES, IDS, check_beyond = _mod.CASES, _mod.IDS, _mod.check_beyond

    pick = [c for c in os.environ.get("MHCPB_CASES", "").split(",") if c]
    for case, name in zip(CASES, IDS):
        if pick and name not in pick:
            continue
        check_beyond(mesh_device, *case)
        print(f"PM.1 beyond == grid: {name} ok", flush=True)
