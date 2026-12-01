# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The COLD twin of the fast server's cell ``decode``: one process, one device session, one build, the tree's kernels
where they are, no memo, no snapshot; the same fixed run (cells/decode.py ``Decode._run``), its outputs saved.

It is run from a LINE's tree through that tree's conftest (link this file into the tree as
``fused/model/tests/test_fast_decode_cold.py``; goal50/fast/jobs.sh cold_decode does), in the cost job's environment:
    HY4_FAST_HOME           the directory of the fast package (this file's parent's parent)
    HY4_FAST_COLD_OUT       the file the outputs go to (torch.save: {"out": [(name, value)...], "ms", "sec"})
    HY4_FAST_COLD_SWITCHES  "K=V;K=V" set for the build (the variant), empty: the switch-off build
    HY4_FAST_COLD_LAYOUTS / _PASSES / _REPLAYS   the run (defaults: the cell's)
``cmp_decode.py`` compares two such files, or one with the server's reference / variant file.
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.tests import test_shape_cost as H


def _package():
    if "hy4_fast" not in sys.modules:
        home = os.environ["HY4_FAST_HOME"]
        spec = importlib.util.spec_from_file_location(
            "hy4_fast", os.path.join(home, "__init__.py"), submodule_search_locations=[home]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules["hy4_fast"] = package
        spec.loader.exec_module(package)
    from hy4_fast import core
    from hy4_fast.cells import decode

    return core, decode


@H.galaxy
@pytest.mark.timeout(0)
def test_decode_cold(mesh_device):
    core, decode = _package()
    decode.Decode.H = H  # (the tree's own test module, imported the ordinary way)
    opts = decode.Decode.parse(
        dict(
            layouts=os.environ.get("HY4_FAST_COLD_LAYOUTS", decode.Decode.defaults["layouts"]),
            passes=os.environ.get("HY4_FAST_COLD_PASSES", decode.Decode.defaults["passes"]),
            replays=os.environ.get("HY4_FAST_COLD_REPLAYS", decode.Decode.defaults["replays"]),
            switches=os.environ.get("HY4_FAST_COLD_SWITCHES", ""),
            memo=0,
        )
    )
    cell, result = decode.Decode(), core.Result()
    out, ms, sec = cell._run(
        SimpleNamespace(device=mesh_device), decode.tree(), opts["switches"], opts, True, result, "cold"
    )
    for line in result.lines:
        logger.info(f"HY4_FAST_COLD {line}")
    if core.MOCK:
        return
    path = os.environ["HY4_FAST_COLD_OUT"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"out": out, "ms": ms, "sec": sec, "switches": opts["switches"]}, path)
    logger.info(f"HY4_FAST_COLD {len(out)} outputs saved to {path}; ms a pass {ms}")
