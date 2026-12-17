# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A Quasar isolate run mocks one valid per tile the real unpack call unpacks, or the other thread waits forever.

SFPU_ISOLATE runs no Dest handoff between math and pack: the TRISC3 SFPU works in Dest alone.
"""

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
from fuser.kernel_generator import generate_kernels
from fuser.sweep import validated_fuser_configs
from helpers.chip_architecture import get_chip_architecture
from helpers.llk_params import PerfRunType
from helpers.test_config import TestConfig
TestConfig.CHIP_ARCH = get_chip_architecture()
rows = []
for name, limit in (("pack_untilize", None), ("pack_untilize_32b", None), ("sfpu_unary", 1)):
    for index, (case, config) in enumerate(validated_fuser_configs(name, FuserConfigSchema.load_definition(name))):
        # sfpu_unary: the first case plus every case production routes to unpack-to-Dest.
        if limit is not None and index >= limit and not config.global_config.unpack_routed:
            continue
        config.operand_registry.allocate_l1_addresses()
        g = config.global_config
        kernels = {}
        for run_type in (None, PerfRunType.MATH_ISOLATE, PerfRunType.UNPACK_ISOLATE, PerfRunType.SFPU_ISOLATE):
            g.profiler_enabled = run_type is not None
            g.perf_run_type = run_type
            kernels[run_type.name if run_type else "FUNCTIONAL"] = generate_kernels(config)
        rows.append([name, case, kernels, config.global_config.unpack_routed])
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
    for name, case, kernels, _ in rows:
        if not name.startswith("pack_untilize"):
            continue
        tiles = set(INIT_TILES.findall(kernels["FUNCTIONAL"]["unpack"]))
        assert tiles == {"1"}, (case, tiles)
        set_counts = set(SET_VALID.findall(kernels["MATH_ISOLATE"]["unpack"]))
        clear_counts = set(CLEAR_VALID.findall(kernels["UNPACK_ISOLATE"]["math"]))
        assert set_counts == tiles, (case, "MATH_ISOLATE", set_counts)
        assert clear_counts == tiles, (case, "UNPACK_ISOLATE", clear_counts)


# Dest handoff and sync set-up the idle math and pack threads must not emit in SFPU_ISOLATE: the TRISC3 SFPU works in
# Dest alone, so a section done would post, SEMGET or ZEROACC a half the SFPU is using.
SFPU_ISOLATE_FORBIDDEN = re.compile(
    r"section_done|t6_semaphore_\w+|_llk_math_pack_sync_init_"
)


def test_sfpu_isolate_emits_no_dest_sync():
    rows = _rows()
    assert any(name == "sfpu_unary" for name, _, _, _ in rows)
    for name, case, kernels, _ in rows:
        for thread in ("math", "pack"):
            source = kernels["SFPU_ISOLATE"][thread]
            found = SFPU_ISOLATE_FORBIDDEN.findall(source)
            assert not found, (name, case, thread, found)
        # The other run types keep the handoff their stand-ins rely on.
        if name == "sfpu_unary":
            assert "_llk_math_dest_section_done_" in kernels["FUNCTIONAL"]["math"], case
            assert (
                "_llk_pack_dest_semaphore_section_done_"
                in kernels["FUNCTIONAL"]["pack"]
            ), case


def test_sfpu_isolate_routed_case_emits_no_dest_sync():
    """A datacopy production routes to unpack-to-Dest feeds the SFPU the same way; it must also run no handoff."""
    routed = {
        case: kernels
        for name, case, kernels, is_routed in _rows()
        if name == "sfpu_unary" and is_routed
    }
    # The Float32 -> Float16_b narrow-Dest case is the one the routing change restored.
    narrow = [
        case
        for case in routed
        if "dest_acc_False" in case
        and case.endswith("operand1_format_Float32__operand2_format_Float16_b")
    ]
    assert narrow, sorted(routed)
    for case, kernels in routed.items():
        for thread in ("math", "pack"):
            found = SFPU_ISOLATE_FORBIDDEN.findall(kernels["SFPU_ISOLATE"][thread])
            assert not found, (case, thread, found)
        assert "_llk_math_dest_section_done_" in kernels["FUNCTIONAL"]["math"], case
        assert (
            "_llk_pack_dest_semaphore_section_done_" in kernels["FUNCTIONAL"]["pack"]
        ), case
