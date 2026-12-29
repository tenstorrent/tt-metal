# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Shared helper for compile-only Quasar SFPLOADMACRO build tests."""

import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from helpers.test_config import TestConfig

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_OBJDUMP = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-objdump"


def build_and_grep_loadmacro(
    node_ids: Sequence[str],
    expected_elfs_by_source: Mapping[str, int],
    elf_glob: str,
    pattern: re.Pattern[str],
    tmp_path: Path,
) -> None:
    """Compile ``node_ids`` on Quasar without ``DISABLE_SFPLOADMACRO`` and grep each ELF for ``pattern``."""
    python_tests = TestConfig.LLK_ROOT / "tests" / "python_tests"
    env = dict(os.environ, CHIP_ARCH="quasar", RUNNER_TEMP=str(tmp_path))
    # Build without the ttsim macro-disable define in a private --compile-producer tree, not another
    # hardware-free session.
    for name in (
        "TT_METAL_DISABLE_SFPLOADMACRO",
        "LLK_HARDWARE_FREE",
        "LLK_HARDWARE_FREE_RUN_ID",
    ):
        env.pop(name, None)

    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *node_ids,
            "--compile-producer",
            "-p",
            "no:cacheprovider",
            "-q",
        ],
        cwd=python_tests,
        env=env,
        capture_output=True,
        text=True,
    )
    # pytest exit 4 = usage error, 5 = nothing collected: a node id no longer exists.
    assert build.returncode not in (4, 5), (
        f"stale node id in node_ids; update it to the test's current parametrisation:\n"
        f"{build.stdout[-2000:]}\n{build.stderr[-1000:]}"
    )
    assert build.returncode == 0, (
        f"tests do not build without DISABLE_SFPLOADMACRO:\n"
        f"{build.stdout[-4000:]}\n{build.stderr[-2000:]}"
    )

    build_root = (tmp_path / "tt-llk-build" / "sources" / "quasar").resolve()
    for source, expected_count in expected_elfs_by_source.items():
        source_dir = (build_root / source).resolve()
        assert source_dir.is_relative_to(build_root), f"invalid source path: {source!r}"
        elfs = sorted(source_dir.glob(elf_glob))
        assert len(elfs) == expected_count, (
            f"{source}: expected {expected_count} ELFs matching {elf_glob!r}, "
            f"found {[str(e) for e in elfs]}"
        )
        for elf in elfs:
            elf_path = elf.resolve()
            assert elf_path.is_relative_to(
                build_root
            ), f"ELF outside build root: {elf_path}"
            disassembly = subprocess.run(
                [str(_OBJDUMP), "-d", "--", str(elf_path)],
                capture_output=True,
                text=True,
                check=True,
                shell=False,
            ).stdout
            assert pattern.search(
                disassembly
            ), f"{elf}: no match for {pattern.pattern!r}; the SFPLOADMACRO path is not in the build"
