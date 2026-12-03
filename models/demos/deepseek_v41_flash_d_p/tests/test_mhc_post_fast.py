# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P.83 (MHC_POST_FAST): the fork's fast mhc_post against its old program on the model's mesh (resident runner, no
model load): ttnn/ttnn/bringup/ds41/mhc_post/tests/unit/test_mhc_post_fast.py's cases, smallest first."""

import importlib.util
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


@mesh_parametrize(timeout_s=900)
def test_mhc_post_fast(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    _mod = _fork_test("test_mhc_post_fast")  # (by path: importing ttnn.bringup.ds41.mhc_post.tests would shadow the op)
    CASES, IDS, check_fast = _mod.CASES, _mod.IDS, _mod.check_fast

    for case, name in zip(CASES, IDS):
        check_fast(mesh_device, *case)
        print(f"P.83 fast == old: {name} ok", flush=True)
