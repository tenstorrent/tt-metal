# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A routed fused case publishes under its own name: its pipeline is not the one its YAML describes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

LLK_ROOT = Path(__file__).resolve().parents[3]

# Quasar-only parser, so a child process; cwd is the root FUSER_CONFIG_DIR is relative to.
CHILD = """
import json, sys
sys.path.insert(0, "tests/python_tests")
from fuser.config_parser import FuserConfigSchema
from fuser.sweep import validated_fuser_configs
from helpers.test_config import TestConfig
from helpers.chip_architecture import get_chip_architecture
TestConfig.CHIP_ARCH = get_chip_architecture()
name = "quasar/sfpu_bessel_i0_i1_dest16"
rows = []
for case, config in validated_fuser_configs(
    name, FuserConfigSchema.load_definition(name), functional_variants=True
):
    g = config.global_config
    to_dest = any(
        getattr(node, "unpack_to_dest", None) is not None and node.unpack_to_dest.value
        for op in config.pipeline for node in op.math_nodes
    )
    rows.append([case, g.test_name, g.unpack_routed, to_dest])
print("ROWS" + json.dumps(rows))
"""


def _rows():
    env = {
        **os.environ,
        "CHIP_ARCH": "quasar",
        "PYTHONPATH": str(LLK_ROOT / "tools" / "python"),
    }
    out = subprocess.run(
        [sys.executable, "-c", CHILD],
        cwd=LLK_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out[out.index("ROWS") + 4 :])


def test_routed_cases_have_their_own_published_name():
    rows = _rows()
    routed = [r for r in rows if r[2]]
    assert routed and any(not r[2] for r in rows)
    published = [r[1] for r in rows]
    # Distinct names: a routed case and its YAML-route twin, and every case, never share a result key.
    assert len(set(published)) == len(published)
    for case, name, is_routed, to_dest in rows:
        # The published identity states the route the generated pipeline really has.
        assert is_routed == to_dest
        assert name.endswith("__unpack_to_dest") == is_routed, (case, name)
