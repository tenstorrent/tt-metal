# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A Float32 input unpacked to a 16-bit Dest, as production does, keeps its sweep id; no routed case is dropped silently."""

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
name = "sfpu_unary"
rows = {}
for case, config in validated_fuser_configs(
    name, FuserConfigSchema.load_definition(name), functional_variants=True
):
    node = config.pipeline[0].math_nodes[0]
    rows[case] = [config.global_config.unpack_routed, node.unpack_A_src.name, node.unpack_A_dst.name, node.dest_format.name]
print("ROWS" + json.dumps(rows))
"""

CASE = "sfpu_unary__dest_acc_False__op1_math1_unpack_to_dest_False__operand1_format_Float32__operand2_format_Float16_b"


def test_float32_in_float16_b_out_without_dest_acc_is_kept():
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
    rows = json.loads(out[out.index("ROWS") + 4 :])
    # Production unpacks the case to Dest, converting Float32 to the Float16_b Dest format.
    assert rows[CASE] == [True, "Float32", "Float16_b", "Float16_b"]
    # Its YAML-route twin is built too.
    assert rows[CASE + "__fpu_path"][0] is False
