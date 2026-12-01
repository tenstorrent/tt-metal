# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""tt-run --transport with tt-metal ranks: two ranks on the mock dual Blackhole galaxy exchange data through ttnn's
distributed context (ttrun_transport_probe.py) over each transport. roce runs where an RDMA device and a UCX-capable
Open MPI exist (TT_SANITY_ROCE_HOME names a separate install), and is skipped elsewhere with the reason."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/tt_metal/distributed/multiprocess/teardown_sanity"))
from sanity_common import (  # noqa: E402
    BINDING,
    MAPPING,
    PYTHON,
    ROCE_HOME,
    TTRUN,
    clean,
    ended,
    mpirun_path,
    run_case,
    transport_unavailable,
)

PROBE = Path(__file__).resolve().parent / "ttrun_transport_probe.py"


@pytest.mark.parametrize("transport", ["tcp", "roce"])
def test_ranks_exchange_data_over_the_transport(transport):
    prefix = f"{ROCE_HOME}/ompi-ucx" if transport == "roce" and ROCE_HOME else None
    why = transport_unavailable(transport, f"{prefix}/bin/mpirun" if prefix else mpirun_path())
    if why:
        pytest.skip(f"{transport}: {why}")
    chosen = ["--transport", transport] + (["--roce-home", ROCE_HOME] if prefix else [])
    cmd = [TTRUN, *chosen, "--rank-binding", str(BINDING), "--mock-cluster-rank-binding", str(MAPPING)]
    cmd += ["--mpi-args", "--allow-run-as-root --oversubscribe", PYTHON, str(PROBE)]
    r = run_case(f"transport_{transport}", {}, 600, cmd=cmd)
    ended(r)
    clean(r)
    assert f"MPI transport: {transport}" in r.log, r.log[-3000:]
    assert set(map(int, re.findall(r"\[transport r=(\d+)\] ok", r.log))) == {0, 1}, r.log[-3000:]
    assert r.exit == 0, r.log[-3000:]
