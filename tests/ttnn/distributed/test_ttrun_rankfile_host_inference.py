# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for rankfile host inference in tt-run.

Run from the repository root without a built ttnn extension:

    python -m pytest --noconftest tests/ttnn/distributed/test_ttrun_rankfile_host_inference.py
"""

import importlib.util
import sys
from pathlib import Path

import pytest

TTRUN_PATH = Path(__file__).resolve().parents[3] / "ttnn" / "ttnn" / "distributed" / "ttrun.py"


def _load_ttrun():
    spec = importlib.util.spec_from_file_location("ttrun_rankfile_host_tests", TTRUN_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ttrun = _load_ttrun()


@pytest.mark.parametrize("keyword", ["slot", "slots"])
def test_normalize_rankfile_mpi_args_infers_host_counts(tmp_path, keyword):
    rankfile = tmp_path / "rankfile"
    rankfile.write_text(f"rank 0=host-a {keyword}=0\nrank 1=host-b {keyword}=0\nrank 2=host-a {keyword}=1\n")

    normalized = ttrun.normalize_rankfile_mpi_args(
        ["--rankfile", str(rankfile)], ttrun.RankfileSyntax.RANKFILE, cwd=tmp_path
    )

    assert normalized[normalized.index("--host") + 1] == "host-a:2,host-b:1"


@pytest.mark.parametrize(("second_slot", "binds"), [("2-3", True), ("1", False)])
def test_rankfile_binds_ranks_checks_both_spellings(tmp_path, second_slot, binds):
    rankfile = tmp_path / "rankfile"
    rankfile.write_text(f"rank 0=host-a slot=0-1\nrank 1=host-a slots={second_slot}\n")

    assert ttrun.rankfile_binds_ranks(rankfile) is binds
