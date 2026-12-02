# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Layer 1, raw MPI: mpirun with one transport's line runs mpi_transport_probe.cpp directly (no tt-run, no rank
wrapper, no tt-metal). Three ranks send 1 B .. 16 MiB around a ring and check every byte."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transport_common as t  # noqa: E402


@pytest.mark.parametrize("transport", ["tcp", "ucx", "roce"])
def test_raw_mpi_ranks_exchange_data(transport):
    why = t.unavailable(transport)
    if why:
        pytest.skip(f"{transport}: {why}")
    rc, log = t.run(t.raw_cmd(transport), 120, env=t.mpi_env(transport))
    assert rc == 0 and t.ok_ranks(log, "mpi_transport") == {0, 1, 2}, log[-3000:]
