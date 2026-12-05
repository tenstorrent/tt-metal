# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A Quasar isolate run mocks one valid per tile the real unpack call unpacks, or the other thread waits forever."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

LLK_ROOT = Path(__file__).resolve().parents[3]

# Quasar-only parser, so a child process; cwd is the root FUSER_CONFIG_DIR is relative to.
CHILD = """
import json, sys
sys.path.insert(0, "tests/python_tests")
from fuser.config_parser import FuserConfigSchema
from fuser.kernel_generator import FusedKernelGenerator
from fuser.sentinel import FuserSentinel
from fuser.sweep import validated_fuser_configs
from helpers.chip_architecture import get_chip_architecture
from helpers.llk_params import PerfRunType
from helpers.test_config import TestConfig
TestConfig.CHIP_ARCH = get_chip_architecture()
rows = []
for name in ("pack_untilize", "pack_untilize_32b"):
    for case, config in validated_fuser_configs(name, FuserConfigSchema.load_definition(name)):
        config.operand_registry.allocate_l1_addresses()
        g = config.global_config
        kernels = {}
        for run_type in (None, PerfRunType.MATH_ISOLATE, PerfRunType.UNPACK_ISOLATE):
            g.profiler_enabled = run_type is not None
            g.perf_run_type = run_type
            g.sentinel = FuserSentinel()
            kernels[run_type.name if run_type else "FUNCTIONAL"] = FusedKernelGenerator(config).generate_all()
        rows.append([case, kernels])
print("ROWS" + json.dumps(rows))
"""

INIT_TILES = re.compile(r"_llk_unpack_unary_operand_init_<[^>]*>\([^;]*, (\w+)\);")
SET_VALID = re.compile(r"_perf_unpack_loop_set_valid<[^>]*>\((\w+)\);")
CLEAR_VALID = re.compile(r"_perf_math_loop_clear_valid<[^>]*>\((\w+)\);")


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


def test_untilize_isolate_mocks_one_valid_per_unpacked_tile():
    rows = _rows()
    assert rows
    for case, kernels in rows:
        tiles = set(INIT_TILES.findall(kernels["FUNCTIONAL"]["unpack"]))
        assert tiles == {"1"}, (case, tiles)
        set_counts = set(SET_VALID.findall(kernels["MATH_ISOLATE"]["unpack"]))
        clear_counts = set(CLEAR_VALID.findall(kernels["UNPACK_ISOLATE"]["math"]))
        assert set_counts == tiles, (case, "MATH_ISOLATE", set_counts)
        assert clear_counts == tiles, (case, "UNPACK_ISOLATE", clear_counts)
